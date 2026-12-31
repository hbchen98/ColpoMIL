import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ContinuousTimeEncoding(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_freqs: int = 8):
        super().__init__()
        freqs = torch.tensor([2.0 ** i * math.pi for i in range(num_freqs)], dtype=torch.float32)
        self.register_buffer("freqs", freqs)
        in_dim = 2 + 4 * num_freqs
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, taus: torch.Tensor, dtaus: torch.Tensor) -> torch.Tensor:
        t_proj = taus.unsqueeze(-1) * self.freqs
        dt_proj = dtaus.unsqueeze(-1) * self.freqs
        feats = torch.cat(
            [
                taus.unsqueeze(-1),
                dtaus.unsqueeze(-1),
                torch.sin(t_proj),
                torch.cos(t_proj),
                torch.sin(dt_proj),
                torch.cos(dt_proj),
            ],
            dim=-1,
        )
        return self.mlp(feats)


class ColpoMIL(nn.Module):
    def __init__(
        self,
        backbone_name: str = "vit_large_patch16_dinov3.lvd1689m",
        pretrained: bool = True,
        hidden_dim: int = 512,
        num_classes: int = 4,
        dropout: float = 0.30,
        drop_path_rate: float = 0.25,
        top_k_patches: int = 16,
        grad_checkpointing: bool = True,
        backbone_chunk: int = 12,
    ):
        super().__init__()
        self.backbone_chunk = backbone_chunk
        self.top_k_patches = top_k_patches
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            dynamic_img_size=True,
        )
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        self.num_prefix = int(getattr(self.backbone, "num_prefix_tokens", 5))
        feat_dim = self.backbone.num_features

        self.patch_norm = nn.LayerNorm(feat_dim)
        self.mod_patch_embed = nn.Embedding(3, feat_dim)
        nn.init.normal_(self.mod_patch_embed.weight, std=0.02)
        self.time_enc = ContinuousTimeEncoding(hidden_dim=256, num_freqs=8)
        self.time_patch_proj = nn.Linear(256, feat_dim)
        nn.init.zeros_(self.time_patch_proj.weight)
        nn.init.zeros_(self.time_patch_proj.bias)
        self.cond_scale = nn.Parameter(torch.tensor(0.10))

        sp_dim = 256
        self.sp_V = nn.Linear(feat_dim, sp_dim)
        self.sp_U = nn.Linear(feat_dim, sp_dim)
        self.sp_w = nn.Linear(sp_dim, 1)

        self.missing_iodine_patch = nn.Parameter(torch.zeros(feat_dim))
        nn.init.trunc_normal_(self.missing_iodine_patch, std=0.02)

        self.abmil_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.phys_proj = nn.Sequential(
            nn.Linear(feat_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.phys_gate = nn.Parameter(torch.tensor(0.25))
        self.out_norm = nn.LayerNorm(hidden_dim)

        self.ms_dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(5)])
        self.cls_head = nn.Linear(hidden_dim, num_classes)
        self.ord_head = nn.Linear(hidden_dim, num_classes - 1)

    def _encode_valid_frames(self, valid_imgs: torch.Tensor) -> torch.Tensor:
        patch_lists = []
        n_valid = valid_imgs.shape[0]
        for start in range(0, n_valid, self.backbone_chunk):
            toks = self.backbone.forward_features(valid_imgs[start : start + self.backbone_chunk])
            patches = self.patch_norm(toks[:, self.num_prefix :, :])
            patch_lists.append(patches)
        return torch.cat(patch_lists, dim=0)

    def forward(
        self,
        images: torch.Tensor,
        modalities: torch.Tensor,
        mask: torch.Tensor,
        taus: torch.Tensor,
        dtaus: torch.Tensor,
        return_attention: bool = False,
    ):
        bsz, max_k, ch, h, w = images.shape
        flat_imgs = images.view(bsz * max_k, ch, h, w)
        flat_mask = mask.view(bsz * max_k)
        valid_imgs = flat_imgs[flat_mask]

        all_p = self._encode_valid_frames(valid_imgs)
        n_patches, feat_dim = all_p.shape[1], all_p.shape[2]

        mod_e = self.mod_patch_embed(modalities)
        t_e = self.time_patch_proj(self.time_enc(taus.to(all_p.dtype), dtaus.to(all_p.dtype)))
        frame_cond = self.cond_scale * (mod_e + t_e)

        joint_list = []
        phys_list = []
        attn_maps = [] if return_attention else None
        ptr = 0

        for b in range(bsz):
            valid_idx = torch.where(mask[b])[0]
            nv = int(valid_idx.numel())
            pb_raw = all_p[ptr : ptr + nv]
            ptr += nv
            mb = modalities[b, valid_idx]
            cb = frame_cond[b, valid_idx].unsqueeze(1)

            pb_cond = pb_raw + cb
            pb_flat = pb_raw.reshape(nv * n_patches, feat_dim)
            pc_flat = pb_cond.reshape(nv * n_patches, feat_dim)

            al = self.sp_w(torch.tanh(self.sp_V(pc_flat)) * torch.sigmoid(self.sp_U(pc_flat))).squeeze(-1)
            aw = F.softmax(al, dim=0)
            z_pool = torch.sum(pb_flat * aw.unsqueeze(-1), dim=0)

            k_sel = min(self.top_k_patches, nv * n_patches)
            tk_vals, tk_idx = torch.topk(al, k=k_sel, dim=0)
            tk_w = F.softmax(tk_vals, dim=0)
            z_peak = torch.sum(pb_flat[tk_idx] * tk_w.unsqueeze(-1), dim=0)

            al_2d = al.view(nv, n_patches)
            is_iod = mb == 1
            is_ac = ~is_iod
            if is_ac.any():
                w_ac = F.softmax(al_2d[is_ac].reshape(-1), dim=0)
                z_ac = torch.sum(pb_raw[is_ac].reshape(-1, feat_dim) * w_ac.unsqueeze(-1), dim=0)
            else:
                z_ac = z_pool

            if is_iod.any():
                w_io = F.softmax(al_2d[is_iod].reshape(-1), dim=0)
                z_io = torch.sum(pb_raw[is_iod].reshape(-1, feat_dim) * w_io.unsqueeze(-1), dim=0)
            else:
                z_io = self.missing_iodine_patch.to(pb_raw.dtype)
            delta_stain = z_ac - z_io

            ac_pos = torch.where(mb == 0)[0]
            if ac_pos.numel() >= 2:
                mid = ac_pos.numel() // 2
                early_idx = ac_pos[:mid]
                late_idx = ac_pos[mid:]
                w_e = F.softmax(al_2d[early_idx].reshape(-1), dim=0)
                z_e = torch.sum(pb_raw[early_idx].reshape(-1, feat_dim) * w_e.unsqueeze(-1), dim=0)
                w_l = F.softmax(al_2d[late_idx].reshape(-1), dim=0)
                z_l = torch.sum(pb_raw[late_idx].reshape(-1, feat_dim) * w_l.unsqueeze(-1), dim=0)
                delta_kin = z_l - z_e
            else:
                delta_kin = torch.zeros_like(z_pool)

            joint_list.append(z_pool)
            phys_list.append(torch.cat([z_peak, delta_stain, delta_kin], dim=-1))
            if return_attention:
                attn_maps.append(
                    {
                        "logits": al_2d.detach().float().cpu(),
                        "exam_weights": aw.view(nv, n_patches).detach().float().cpu(),
                        "frame_weights": F.softmax(al_2d, dim=-1).detach().float().cpu(),
                    }
                )

        z_joint_mat = torch.stack(joint_list, dim=0)
        z_phys_mat = torch.stack(phys_list, dim=0)
        bag_feat = self.out_norm(self.abmil_proj(z_joint_mat) + self.phys_gate * self.phys_proj(z_phys_mat))
        cls_logits = sum(self.cls_head(d(bag_feat)) for d in self.ms_dropouts) / len(self.ms_dropouts)
        ord_logits = sum(self.ord_head(d(bag_feat)) for d in self.ms_dropouts) / len(self.ms_dropouts)
        if return_attention:
            return cls_logits, ord_logits, attn_maps
        return cls_logits, ord_logits


class MatchedABMIL(nn.Module):
    def __init__(
        self,
        backbone_name: str = "vit_large_patch16_dinov3.lvd1689m",
        pretrained: bool = True,
        hidden_dim: int = 512,
        num_classes: int = 4,
        dropout: float = 0.30,
        drop_path_rate: float = 0.25,
        grad_checkpointing: bool = True,
        backbone_chunk: int = 12,
    ):
        super().__init__()
        self.backbone_chunk = backbone_chunk
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=drop_path_rate,
            dynamic_img_size=True,
        )
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        self.num_prefix = int(getattr(self.backbone, "num_prefix_tokens", 5))
        feat_dim = self.backbone.num_features
        self.patch_norm = nn.LayerNorm(feat_dim)

        sp_dim = 256
        self.sp_V = nn.Linear(feat_dim, sp_dim)
        self.sp_U = nn.Linear(feat_dim, sp_dim)
        self.sp_w = nn.Linear(sp_dim, 1)

        self.abmil_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.ms_dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(5)])
        self.cls_head = nn.Linear(hidden_dim, num_classes)
        self.ord_head = nn.Linear(hidden_dim, num_classes - 1)

    def forward(
        self,
        images: torch.Tensor,
        modalities: torch.Tensor,
        mask: torch.Tensor,
        taus: torch.Tensor,
        dtaus: torch.Tensor,
        return_attention: bool = False,
    ):
        bsz, max_k, ch, h, w = images.shape
        flat_imgs = images.view(bsz * max_k, ch, h, w)
        flat_mask = mask.view(bsz * max_k)
        valid_imgs = flat_imgs[flat_mask]

        patch_lists = []
        for start in range(0, valid_imgs.shape[0], self.backbone_chunk):
            toks = self.backbone.forward_features(valid_imgs[start : start + self.backbone_chunk])
            patch_lists.append(self.patch_norm(toks[:, self.num_prefix :, :]))
        all_p = torch.cat(patch_lists, dim=0)
        n_patches, feat_dim = all_p.shape[1], all_p.shape[2]

        pooled = []
        attn_maps = [] if return_attention else None
        ptr = 0
        for b in range(bsz):
            nv = int(mask[b].sum().item())
            pb = all_p[ptr : ptr + nv]
            ptr += nv
            pb_flat = pb.reshape(nv * n_patches, feat_dim)
            al = self.sp_w(torch.tanh(self.sp_V(pb_flat)) * torch.sigmoid(self.sp_U(pb_flat))).squeeze(-1)
            aw = F.softmax(al, dim=0)
            pooled.append(torch.sum(pb_flat * aw.unsqueeze(-1), dim=0))
            if return_attention:
                al_2d = al.view(nv, n_patches)
                attn_maps.append(
                    {
                        "logits": al_2d.detach().float().cpu(),
                        "exam_weights": aw.view(nv, n_patches).detach().float().cpu(),
                        "frame_weights": F.softmax(al_2d, dim=-1).detach().float().cpu(),
                    }
                )

        bag_feat = self.out_norm(self.abmil_proj(torch.stack(pooled, dim=0)))
        cls_logits = sum(self.cls_head(d(bag_feat)) for d in self.ms_dropouts) / len(self.ms_dropouts)
        ord_logits = sum(self.ord_head(d(bag_feat)) for d in self.ms_dropouts) / len(self.ms_dropouts)
        if return_attention:
            return cls_logits, ord_logits, attn_maps
        return cls_logits, ord_logits
