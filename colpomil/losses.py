import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibratedOrdinalLoss(nn.Module):
    def __init__(self, class_weights=None, label_smoothing: float = 0.05, ord_weight: float = 0.40):
        super().__init__()
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)
        self.label_smoothing = label_smoothing
        self.ord_weight = ord_weight

    def forward(self, cls_logits: torch.Tensor, ord_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            cls_logits,
            targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )
        thresholds = torch.arange(1, cls_logits.shape[-1], device=targets.device).unsqueeze(0)
        ord_targets = (targets.unsqueeze(1) >= thresholds).float()
        ord_w = torch.tensor([[1.0, 1.2, 1.2]], device=targets.device, dtype=ord_logits.dtype)
        ord_loss = (F.binary_cross_entropy_with_logits(ord_logits, ord_targets, reduction="none") * ord_w).mean()
        return ce_loss + self.ord_weight * ord_loss


def combine_probs(cls_logits: np.ndarray, ord_logits: np.ndarray, alpha: float = 0.75) -> np.ndarray:
    ex = np.exp(cls_logits - cls_logits.max(axis=1, keepdims=True))
    p_cat = ex / ex.sum(axis=1, keepdims=True)
    c = 1.0 / (1.0 + np.exp(-np.clip(ord_logits, -30.0, 30.0)))
    c = np.minimum.accumulate(c, axis=1)
    p_ord = np.zeros_like(p_cat)
    p_ord[:, 0] = 1.0 - c[:, 0]
    p_ord[:, 1] = c[:, 0] - c[:, 1]
    p_ord[:, 2] = c[:, 1] - c[:, 2]
    p_ord[:, 3] = c[:, 2]
    p_ord = np.clip(p_ord, 0.0, 1.0)
    p_ord = p_ord / np.maximum(p_ord.sum(axis=1, keepdims=True), 1e-8)
    probs = alpha * p_cat + (1.0 - alpha) * p_ord
    return probs / probs.sum(axis=1, keepdims=True)
