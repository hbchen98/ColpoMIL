import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .losses import combine_probs


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def build_optimizer_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    llrd: float = 0.88,
) -> list:
    max_blk = -1
    for name, _ in model.named_parameters():
        if name.startswith("backbone.blocks."):
            parts = name.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                max_blk = max(max_blk, int(parts[2]))
    num_layers = max(1, max_blk + 2)

    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = (
            (param.ndim == 1)
            or name.endswith(".bias")
            or ("norm" in name.lower())
            or ("token" in name.lower())
            or ("pos_embed" in name.lower())
        )
        wd = 0.0 if no_decay else weight_decay
        if not name.startswith("backbone."):
            lr = head_lr
            gid = ("head", wd)
        else:
            if name.startswith("backbone.blocks."):
                layer_id = int(name.split(".")[2]) + 1
            elif any(k in name for k in ("patch_embed", "pos_embed", "cls_token", "reg_token", "rope")):
                layer_id = 0
            else:
                layer_id = num_layers
            lr = backbone_lr * (llrd ** (num_layers - layer_id))
            gid = (f"bb_{layer_id}", wd)
        if gid not in groups:
            groups[gid] = {"params": [], "lr": lr, "weight_decay": wd}
        groups[gid]["params"].append(param)
    return list(groups.values())


def center_zoom_batch(imgs: torch.Tensor, ratio: float = 0.875) -> torch.Tensor:
    bsz, max_k, ch, h, w = imgs.shape
    ch_crop, cw_crop = int(h * ratio), int(w * ratio)
    y0, x0 = (h - ch_crop) // 2, (w - cw_crop) // 2
    cropped = imgs[:, :, :, y0 : y0 + ch_crop, x0 : x0 + cw_crop].reshape(bsz * max_k, ch, ch_crop, cw_crop)
    zoomed = F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)
    return zoomed.view(bsz, max_k, ch, h, w)


@torch.no_grad()
def predict_loader(model: nn.Module, loader, device: torch.device, tta_mode: str = "ms5"):
    model.eval()
    all_cls, all_ord, all_y, all_ids = [], [], [], []
    for batch in loader:
        imgs = batch["images"].to(device, non_blocking=True)
        mods = batch["modalities"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        taus = batch["taus"].to(device, non_blocking=True)
        dtaus = batch["dtaus"].to(device, non_blocking=True)

        if tta_mode == "none":
            views = [imgs]
        elif tta_mode == "flip4":
            views = [imgs, torch.flip(imgs, [-1]), torch.flip(imgs, [-2]), torch.flip(imgs, [-2, -1])]
        else:
            z = center_zoom_batch(imgs, 0.875)
            views = [imgs, torch.flip(imgs, [-1]), torch.flip(imgs, [-2]), z, torch.flip(z, [-1])]

        cls_sum = 0.0
        ord_sum = 0.0
        for view in views:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                cl, ol = model(view, mods, mask, taus, dtaus)
            cls_sum = cls_sum + cl.float()
            ord_sum = ord_sum + ol.float()

        nv = float(len(views))
        all_cls.append((cls_sum / nv).cpu().numpy())
        all_ord.append((ord_sum / nv).cpu().numpy())
        all_y.append(batch["label"].numpy())
        all_ids.extend(batch["exam_id"])

    cls_np = np.concatenate(all_cls, axis=0)
    ord_np = np.concatenate(all_ord, axis=0)
    y_np = np.concatenate(all_y, axis=0)
    probs = combine_probs(cls_np, ord_np, alpha=0.75)
    return y_np, probs, cls_np, ord_np, all_ids
