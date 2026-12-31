import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

CLASS_NAMES = ["Normal", "LSIL", "HSIL", "Cancer"]


def compute_four_grade_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2, 3])
    res = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, preds, weights="quadratic")),
        "confusion_matrix": cm.tolist(),
    }
    per_cls = {}
    for c_i, cname in enumerate(CLASS_NAMES):
        y_bin = (y_true == c_i).astype(int)
        p_bin = (preds == c_i).astype(int)
        tp = int(((y_bin == 1) & (p_bin == 1)).sum())
        fn = int(((y_bin == 1) & (p_bin == 0)).sum())
        tn = int(((y_bin == 0) & (p_bin == 0)).sum())
        fp = int(((y_bin == 0) & (p_bin == 1)).sum())
        per_cls[cname] = {
            "sens": round(tp / max(1, tp + fn), 4),
            "spec": round(tn / max(1, tn + fp), 4),
            "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4),
            "auc": round(float(roc_auc_score(y_bin, probs[:, c_i])), 4) if len(np.unique(y_bin)) > 1 else float("nan"),
        }
    res["per_class"] = per_cls
    for name, thresh in [("LSIL+", 1), ("HSIL+", 2), ("Cancer", 3)]:
        y_bin = (y_true >= thresh).astype(int)
        res[f"auc_{name}"] = (
            round(float(roc_auc_score(y_bin, probs[:, thresh:].sum(axis=1))), 4)
            if len(np.unique(y_bin)) > 1
            else float("nan")
        )
    return res


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1)
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks + 1.0
    return out


def delong_roc_test(y_true: np.ndarray, pred1: np.ndarray, pred2: np.ndarray):
    y = np.asarray(y_true, dtype=int)
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())
    aucs, v10s, v01s = [], [], []
    for pred in (pred1, pred2):
        p = np.asarray(pred, dtype=float)
        x_pos, y_neg = p[pos], p[neg]
        tx = _compute_midrank(x_pos)
        ty = _compute_midrank(y_neg)
        tz = _compute_midrank(np.concatenate([x_pos, y_neg]))
        auc = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
        v10 = (tz[:m] - tx) / n
        v01 = 1.0 - (tz[m:] - ty) / m
        aucs.append(auc)
        v10s.append(v10)
        v01s.append(v01)
    s10 = np.cov(v10s)
    s01 = np.cov(v01s)
    cov = s10 / m + s01 / n
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    z = diff / np.sqrt(max(var, 1e-12))
    pval = 2.0 * norm.sf(abs(z))
    return float(aucs[0]), float(aucs[1]), float(diff), float(pval)


def ece_score(y_bin: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    y_bin = np.asarray(y_bin, dtype=float)
    prob = np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (prob >= lo) & (prob <= hi if i == n_bins - 1 else prob < hi)
        if in_bin.sum() > 0:
            ece += (in_bin.sum() / len(y_bin)) * abs(y_bin[in_bin].mean() - prob[in_bin].mean())
    return float(ece)


def brier_score(y_bin: np.ndarray, prob: np.ndarray) -> float:
    return float(brier_score_loss(np.asarray(y_bin, dtype=int), np.asarray(prob, dtype=float)))


def patient_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    patient_ids: np.ndarray,
    metric_fn,
    n_boot: int = 2000,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    pids = np.asarray(patient_ids)
    uniq = np.unique(pids)
    pid_to_idx = {p: np.where(pids == p)[0] for p in uniq}
    vals = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(float(metric_fn(y_true[idx], scores[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(metric_fn(y_true, scores)), float(lo), float(hi)
