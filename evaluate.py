import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from colpomil import (
    ColpoMIL,
    ColposcopyExamDataset,
    MatchedABMIL,
    MultimodalClinicalFusion,
    PlattScaler,
    combine_probs,
    compute_four_grade_metrics,
    decision_curve_analysis,
    ece_score,
    evaluate_operating_thresholds,
    patient_bootstrap_ci,
)
from colpomil.metrics import brier_score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--preds_npz", type=str, required=True)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--model", type=str, choices=["colpomil", "abmil"], default="colpomil")
    p.add_argument("--backbone", type=str, default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--patient_id_col", type=str, default="patient_id")
    p.add_argument("--exam_id_col", type=str, default="exam_id")
    p.add_argument("--paths_col", type=str, default="image_paths")
    p.add_argument("--modalities_col", type=str, default="modalities")
    p.add_argument("--rel_times_col", type=str, default="rel_times")
    p.add_argument("--sorted_order_col", type=str, default="sorted_order")
    p.add_argument("--label_col", type=str, default="grade")
    p.add_argument("--run_stress_tests", action="store_true")
    p.add_argument("--n_boot", type=int, default=2000)
    return p.parse_args()


def _align(df: pd.DataFrame, ids, exam_id_col: str) -> pd.DataFrame:
    indexed = df.set_index(df[exam_id_col].astype(str))
    return indexed.loc[[str(x) for x in ids]].reset_index(drop=True)


@torch.no_grad()
def _run_perturbation(model, loader, device: torch.device, mode: str):
    all_y, all_p, all_paired = [], [], []
    for batch in loader:
        imgs = batch["images"].clone()
        mods = batch["modalities"].clone()
        mask = batch["mask"].clone()
        taus = batch["taus"].clone()
        dtaus = batch["dtaus"].clone()

        for b in range(imgs.shape[0]):
            has_ac = bool(((mods[b] == 0) & mask[b]).any().item())
            has_io = bool(((mods[b] == 1) & mask[b]).any().item())
            all_paired.append(has_ac and has_io)
            if mode == "drop_iodine":
                is_iod = (mods[b] == 1) & mask[b]
                if is_iod.any() and (mask[b] & (~is_iod)).any():
                    mask[b, is_iod] = False
                    imgs[b, is_iod] = 0.0
                    mods[b, is_iod] = 0
                    taus[b, is_iod] = 0.0
                    dtaus[b, is_iod] = 0.0
            elif mode == "reverse_acetic":
                ac_idx = torch.where((mods[b] == 0) & mask[b])[0]
                if len(ac_idx) >= 2:
                    imgs[b, ac_idx] = imgs[b, torch.flip(ac_idx, [0])]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cl, ol = model(imgs.to(device), mods.to(device), mask.to(device), taus.to(device), dtaus.to(device))
        probs = combine_probs(cl.float().cpu().numpy(), ol.float().cpu().numpy())
        all_y.append(batch["label"].numpy())
        all_p.append(probs)
    return np.concatenate(all_y), np.concatenate(all_p), np.array(all_paired, dtype=bool)


def main():
    args = parse_args()
    df = pd.read_csv(args.manifest)
    data = np.load(args.preds_npz, allow_pickle=True)
    va_y, va_p, va_ids = data["val_y"], data["val_probs"], data["val_ids"]
    te_y, te_p, te_ids = data["test_y"], data["test_probs"], data["test_ids"]

    va_meta = _align(df, va_ids, args.exam_id_col)
    te_meta = _align(df, te_ids, args.exam_id_col)

    va_h = (va_y >= 2).astype(int)
    te_h = (te_y >= 2).astype(int)
    va_c = (va_y == 3).astype(int)
    te_c = (te_y == 3).astype(int)

    p_va_h = va_p[:, 2:].sum(axis=1)
    p_te_h = te_p[:, 2:].sum(axis=1)
    p_va_c = va_p[:, 3]
    p_te_c = te_p[:, 3]

    platt_h = PlattScaler().fit(p_va_h, va_h)
    p_te_h_cal = platt_h.predict_proba(p_te_h)

    va_pids = va_meta[args.patient_id_col].astype(str).values
    te_pids = te_meta[args.patient_id_col].astype(str).values

    out = {
        "four_grade_metrics": compute_four_grade_metrics(te_y, te_p),
        "hsil_plus_auc_ci95": patient_bootstrap_ci(te_h, p_te_h, te_pids, roc_auc_score, n_boot=args.n_boot),
        "cancer_auc_ci95": patient_bootstrap_ci(te_c, p_te_c, te_pids, roc_auc_score, n_boot=args.n_boot),
        "calibration_vision_raw": {"brier": brier_score(te_h, p_te_h), "ece": ece_score(te_h, p_te_h)},
        "calibration_vision_platt": {"brier": brier_score(te_h, p_te_h_cal), "ece": ece_score(te_h, p_te_h_cal)},
        "thresholds_vision_raw": evaluate_operating_thresholds(te_y, p_te_h),
        "thresholds_vision_platt": evaluate_operating_thresholds(te_y, p_te_h_cal),
    }

    if all(col in va_meta.columns for col in ("age", "hpv", "tct", "tz_type")):
        mm_h = MultimodalClinicalFusion().fit(p_va_h, va_meta, va_h, va_pids)
        p_te_mm_h = mm_h.predict_proba(p_te_h, te_meta)
        mm_c = MultimodalClinicalFusion().fit(p_va_c, va_meta, va_c, va_pids)
        p_te_mm_c = mm_c.predict_proba(p_te_c, te_meta)
        thresholds = np.round(np.arange(0.05, 0.605, 0.01), 2)
        out["multimodal"] = {
            "best_c_hsil_plus": mm_h.best_c,
            "best_c_cancer": mm_c.best_c,
            "hsil_plus_auc_ci95": patient_bootstrap_ci(te_h, p_te_mm_h, te_pids, roc_auc_score, n_boot=args.n_boot),
            "cancer_auc_ci95": patient_bootstrap_ci(te_c, p_te_mm_c, te_pids, roc_auc_score, n_boot=args.n_boot),
            "calibration": {"brier": brier_score(te_h, p_te_mm_h), "ece": ece_score(te_h, p_te_mm_h)},
            "thresholds": evaluate_operating_thresholds(te_y, p_te_mm_h),
            "dca": decision_curve_analysis(te_h, p_te_mm_h, thresholds),
        }

    if args.run_stress_tests and args.checkpoint is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cls = ColpoMIL if args.model == "colpomil" else MatchedABMIL
        model = cls(backbone_name=args.backbone, pretrained=False, grad_checkpointing=False).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        te_ds = ColposcopyExamDataset(
            te_meta,
            paths_col=args.paths_col,
            modalities_col=args.modalities_col,
            rel_times_col=args.rel_times_col,
            sorted_order_col=args.sorted_order_col,
            label_col=args.label_col,
            exam_id_col=args.exam_id_col,
            is_train=False,
        )
        te_loader = DataLoader(te_ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
        yb, pb, paired = _run_perturbation(model, te_loader, device, "baseline")
        yi, pi, _ = _run_perturbation(model, te_loader, device, "drop_iodine")
        yr, pr, _ = _run_perturbation(model, te_loader, device, "reverse_acetic")
        out["perturbation_stress_tests"] = {
            "all_baseline": compute_four_grade_metrics(yb, pb),
            "all_drop_iodine": compute_four_grade_metrics(yi, pi),
            "all_reverse_acetic": compute_four_grade_metrics(yr, pr),
            "paired_n": int(paired.sum()),
            "paired_baseline": compute_four_grade_metrics(yb[paired], pb[paired]),
            "paired_drop_iodine": compute_four_grade_metrics(yi[paired], pi[paired]),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
