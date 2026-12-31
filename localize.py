import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import wilcoxon
from torchvision import transforms
from colpomil import ColpoMIL
from colpomil.dataset import IMAGENET_MEAN, IMAGENET_STD


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--backbone", type=str, default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--img_h", type=int, default=384)
    p.add_argument("--img_w", type=int, default=512)
    p.add_argument("--top_k", type=int, default=16)
    p.add_argument("--n_boot", type=int, default=2000)
    return p.parse_args()


def _gaussian_prior(grid_h: int, grid_w: int, sigma: float = 0.30) -> np.ndarray:
    yy = np.linspace(-1.0, 1.0, grid_h)
    xx = np.linspace(-1.0, 1.0, grid_w)
    yg, xg = np.meshgrid(yy, xx, indexing="ij")
    g = np.exp(-0.5 * (xg ** 2 + yg ** 2) / (sigma ** 2))
    return g / g.sum()


def _score_map(attn_2d: np.ndarray, mask_2d: np.ndarray, top_k: int) -> dict:
    flat_a = attn_2d.reshape(-1)
    flat_m = (mask_2d.reshape(-1) > 0.5).astype(float)
    top1 = int(np.argmax(flat_a))
    topk_idx = np.argsort(flat_a)[-top_k:]
    return {
        "pointing": float(flat_m[top1]),
        "topk_precision": float(flat_m[topk_idx].mean()),
        "in_lesion_mass": float((flat_a * flat_m).sum()),
        "chance": float(flat_m.mean()),
    }


def _bootstrap_ratio(model_vals: np.ndarray, base_vals: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(model_vals)
    ratios = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        denom = float(base_vals[idx].mean())
        if denom > 1e-12:
            ratios.append(float(model_vals[idx].mean()) / denom)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(model_vals.mean() / max(base_vals.mean(), 1e-12)), float(lo), float(hi)


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ColpoMIL(backbone_name=args.backbone, pretrained=False, grad_checkpointing=False).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    grid_h, grid_w = args.img_h // 16, args.img_w // 16
    tf = transforms.Compose(
        [
            transforms.Resize((args.img_h, args.img_w)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    df = pd.read_csv(args.manifest)
    frame_records = []
    for case_id, grp in df.groupby("case_id", sort=True):
        grp = grp.reset_index(drop=True)
        n = len(grp)
        imgs = torch.zeros((1, n, 3, args.img_h, args.img_w), dtype=torch.float32)
        mods = torch.zeros((1, n), dtype=torch.long)
        mask = torch.ones((1, n), dtype=torch.bool)
        taus = torch.linspace(0.0, 1.0, steps=n).unsqueeze(0)
        dtaus = torch.zeros((1, n), dtype=torch.float32)
        if n > 1:
            dtaus[0, 1:] = taus[0, 1:] - taus[0, :-1]

        mask_grids = []
        for k, row in grp.iterrows():
            with Image.open(row["image_path"]) as im:
                imgs[0, k] = tf(im.convert("RGB"))
            mods[0, k] = int(row.get("modality", 0))
            with Image.open(row["mask_path"]) as m_im:
                m_small = np.array(m_im.convert("L").resize((grid_w, grid_h), Image.BILINEAR), dtype=float) / 255.0
            mask_grids.append(m_small)

        _, _, attn_maps = model(
            imgs.to(device),
            mods.to(device),
            mask.to(device),
            taus.to(device),
            dtaus.to(device),
            return_attention=True,
        )
        fw = attn_maps[0]["frame_weights"].numpy().reshape(n, grid_h, grid_w)
        for k in range(n):
            frame_records.append({"case_id": str(case_id), "attn": fw[k], "mask": mask_grids[k]})

    g_prior = _gaussian_prior(grid_h, grid_w)
    cases = sorted({r["case_id"] for r in frame_records})
    all_attn = np.stack([r["attn"] for r in frame_records], axis=0)
    case_arr = np.array([r["case_id"] for r in frame_records])

    per_case = {k: [] for k in ("m_pt", "m_tk", "m_ms", "ch", "g_pt", "g_tk", "g_ms", "l_pt", "l_tk", "l_ms")}
    for cid in cases:
        loco_prior = all_attn[case_arr != cid].mean(axis=0)
        loco_prior = loco_prior / max(loco_prior.sum(), 1e-12)
        c_recs = [r for r in frame_records if r["case_id"] == cid]
        s_m = [_score_map(r["attn"], r["mask"], args.top_k) for r in c_recs]
        s_g = [_score_map(g_prior, r["mask"], args.top_k) for r in c_recs]
        s_l = [_score_map(loco_prior, r["mask"], args.top_k) for r in c_recs]
        per_case["m_pt"].append(float(np.mean([x["pointing"] for x in s_m])))
        per_case["m_tk"].append(float(np.mean([x["topk_precision"] for x in s_m])))
        per_case["m_ms"].append(float(np.mean([x["in_lesion_mass"] for x in s_m])))
        per_case["ch"].append(float(np.mean([x["chance"] for x in s_m])))
        per_case["g_pt"].append(float(np.mean([x["pointing"] for x in s_g])))
        per_case["g_tk"].append(float(np.mean([x["topk_precision"] for x in s_g])))
        per_case["g_ms"].append(float(np.mean([x["in_lesion_mass"] for x in s_g])))
        per_case["l_pt"].append(float(np.mean([x["pointing"] for x in s_l])))
        per_case["l_tk"].append(float(np.mean([x["topk_precision"] for x in s_l])))
        per_case["l_ms"].append(float(np.mean([x["in_lesion_mass"] for x in s_l])))

    arr = {k: np.array(v, dtype=float) for k, v in per_case.items()}
    summary = {"n_cases": len(cases), "n_frames": len(frame_records)}
    for name, mk, gk, lk in [
        ("pointing_game", "m_pt", "g_pt", "l_pt"),
        ("top_k_precision", "m_tk", "g_tk", "l_tk"),
        ("in_lesion_mass", "m_ms", "g_ms", "l_ms"),
    ]:
        ratio, lo, hi = _bootstrap_ratio(arr[mk], arr["ch"], n_boot=args.n_boot)
        summary[name] = {
            "model_mean": float(arr[mk].mean()),
            "chance_mean": float(arr["ch"].mean()),
            "gaussian_mean": float(arr[gk].mean()),
            "loco_mean": float(arr[lk].mean()),
            "enrichment_vs_chance": [ratio, lo, hi],
            "p_vs_chance": float(wilcoxon(arr[mk], arr["ch"]).pvalue),
            "p_vs_gaussian": float(wilcoxon(arr[mk], arr[gk]).pvalue),
            "p_vs_loco": float(wilcoxon(arr[mk], arr[lk]).pvalue),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
