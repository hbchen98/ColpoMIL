import argparse
import json
import math
import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from colpomil import (
    CalibratedOrdinalLoss,
    ColpoMIL,
    ColposcopyExamDataset,
    MatchedABMIL,
    ModelEMA,
    build_optimizer_groups,
    compute_four_grade_metrics,
    predict_loader,
    seed_everything,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--model", type=str, choices=["colpomil", "abmil"], default="colpomil")
    p.add_argument("--backbone", type=str, default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--paths_col", type=str, default="image_paths")
    p.add_argument("--modalities_col", type=str, default="modalities")
    p.add_argument("--rel_times_col", type=str, default="rel_times")
    p.add_argument("--sorted_order_col", type=str, default="sorted_order")
    p.add_argument("--label_col", type=str, default="grade")
    p.add_argument("--exam_id_col", type=str, default="exam_id")
    p.add_argument("--img_h", type=int, default=384)
    p.add_argument("--img_w", type=int, default=512)
    p.add_argument("--max_k", type=int, default=6)
    p.add_argument("--top_k_patches", type=int, default=16)
    p.add_argument("--iodine_dropout_p", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--backbone_chunk", type=int, default=12)
    p.add_argument("--backbone_lr", type=float, default=3.5e-5)
    p.add_argument("--head_lr", type=float, default=3.0e-4)
    p.add_argument("--llrd", type=float, default=0.88)
    p.add_argument("--freeze_backbone_epochs", type=int, default=1)
    p.add_argument("--sampling_power", type=float, default=0.25)
    p.add_argument("--class_weights", type=str, default="1.0,1.0,1.15,1.05")
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--drop_path", type=float, default=0.25)
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--ema_decay", type=float, default=0.992)
    p.add_argument("--tta_mode", type=str, choices=["none", "flip4", "ms5"], default="ms5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--no_central_crop", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.manifest)
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    ds_kwargs = dict(
        img_h=args.img_h,
        img_w=args.img_w,
        max_k=args.max_k,
        paths_col=args.paths_col,
        modalities_col=args.modalities_col,
        rel_times_col=args.rel_times_col,
        sorted_order_col=args.sorted_order_col,
        label_col=args.label_col,
        exam_id_col=args.exam_id_col,
        central_crop=not args.no_central_crop,
    )
    stain_drop = args.iodine_dropout_p if args.model == "colpomil" else 0.0
    tr_ds = ColposcopyExamDataset(tr_df, iodine_dropout_p=stain_drop, is_train=True, **ds_kwargs)
    va_ds = ColposcopyExamDataset(va_df, iodine_dropout_p=0.0, is_train=False, **ds_kwargs)
    te_ds = ColposcopyExamDataset(te_df, iodine_dropout_p=0.0, is_train=False, **ds_kwargs)

    labels_np = tr_df[args.label_col].astype(int).values
    cls_counts = np.bincount(labels_np, minlength=4).astype(np.float64)
    cls_w = (1.0 / np.maximum(cls_counts, 1.0)) ** args.sampling_power
    sampler = WeightedRandomSampler(cls_w[labels_np], num_samples=len(tr_df), replacement=True)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    if args.model == "colpomil":
        model = ColpoMIL(
            backbone_name=args.backbone,
            pretrained=True,
            hidden_dim=512,
            num_classes=4,
            dropout=args.dropout,
            drop_path_rate=args.drop_path,
            top_k_patches=args.top_k_patches,
            grad_checkpointing=True,
            backbone_chunk=args.backbone_chunk,
        ).to(device)
    else:
        model = MatchedABMIL(
            backbone_name=args.backbone,
            pretrained=True,
            hidden_dim=512,
            num_classes=4,
            dropout=args.dropout,
            drop_path_rate=args.drop_path,
            grad_checkpointing=True,
            backbone_chunk=args.backbone_chunk,
        ).to(device)

    ema = ModelEMA(model, decay=args.ema_decay)
    cw_vals = [float(x) for x in args.class_weights.split(",")]
    criterion = CalibratedOrdinalLoss(
        class_weights=torch.tensor(cw_vals, dtype=torch.float32, device=device),
        label_smoothing=0.05,
        ord_weight=0.40,
    )
    opt_groups = build_optimizer_groups(model, args.backbone_lr, args.head_lr, args.weight_decay, llrd=args.llrd)
    optimizer = torch.optim.AdamW(opt_groups)

    total_steps = args.epochs * math.ceil(len(tr_loader) / args.grad_accum)
    warmup_steps = max(1, int(0.12 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps))),
    )

    best_score = -1.0
    best_ckpt = os.path.join(args.out_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        freeze_now = epoch <= args.freeze_backbone_epochs
        for param in model.backbone.parameters():
            param.requires_grad_(not freeze_now)
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(tr_loader, 1):
            imgs = batch["images"].to(device, non_blocking=True)
            mods = batch["modalities"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            taus = batch["taus"].to(device, non_blocking=True)
            dtaus = batch["dtaus"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                cls_l, ord_l = model(imgs, mods, mask, taus, dtaus)
                loss = criterion(cls_l, ord_l, labels) / args.grad_accum
            loss.backward()
            running_loss += loss.item() * args.grad_accum
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                ema.update(model)

        eval_net = ema.ema if epoch >= 3 else model
        va_y, va_p, _, _, _ = predict_loader(eval_net, va_loader, device, tta_mode="none")
        va_m = compute_four_grade_metrics(va_y, va_p)
        score = 0.30 * va_m["accuracy"] + 0.25 * va_m["macro_f1"] + 0.25 * va_m["qwk"] + 0.20 * va_m["auc_HSIL+"]
        if score > best_score:
            best_score = score
            torch.save({"model": eval_net.state_dict(), "epoch": epoch, "val_metrics": va_m}, best_ckpt)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({time.time() - t0:.1f}s) "
            f"loss={running_loss / max(1, n_batches):.4f} "
            f"val_acc={va_m['accuracy']:.4f} val_bal={va_m['balanced_accuracy']:.4f} "
            f"val_mF1={va_m['macro_f1']:.4f} val_qwk={va_m['qwk']:.4f} val_hsil_auc={va_m['auc_HSIL+']:.4f}",
            flush=True,
        )

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    va_y, va_p, va_cls, va_ord, va_ids = predict_loader(model, va_loader, device, tta_mode=args.tta_mode)
    te_y, te_p, te_cls, te_ord, te_ids = predict_loader(model, te_loader, device, tta_mode=args.tta_mode)
    te_m = compute_four_grade_metrics(te_y, te_p)

    np.savez(
        os.path.join(args.out_dir, "predictions.npz"),
        val_y=va_y,
        val_probs=va_p,
        val_cls=va_cls,
        val_ord=va_ord,
        val_ids=np.array(va_ids),
        test_y=te_y,
        test_probs=te_p,
        test_cls=te_cls,
        test_ord=te_ord,
        test_ids=np.array(te_ids),
    )
    with open(os.path.join(args.out_dir, "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": int(ckpt["epoch"]),
                "val_metrics": compute_four_grade_metrics(va_y, va_p),
                "test_metrics": te_m,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
