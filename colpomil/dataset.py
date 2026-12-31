import json
import random
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def apply_central_crop(im: Image.Image) -> Image.Image:
    w, h = im.size
    return im.crop((int(w * 0.10), int(h * 0.15), int(w * 0.90), int(h * 0.95)))


class RandomSharpnessBlur:
    def __init__(self, p: float = 0.35):
        self.p = p

    def __call__(self, im: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return im
        if random.random() < 0.5:
            return im.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.1)))
        return im.filter(ImageFilter.UnsharpMask(radius=1.0, percent=random.randint(60, 130), threshold=2))


class ColposcopyExamDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        img_h: int = 384,
        img_w: int = 512,
        max_k: int = 6,
        paths_col: str = "image_paths",
        modalities_col: str = "modalities",
        rel_times_col: str = "rel_times",
        sorted_order_col: str = "sorted_order",
        label_col: str = "grade",
        exam_id_col: str = "exam_id",
        central_crop: bool = True,
        iodine_dropout_p: float = 0.0,
        is_train: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.img_h = img_h
        self.img_w = img_w
        self.max_k = max_k
        self.paths_col = paths_col
        self.modalities_col = modalities_col
        self.rel_times_col = rel_times_col
        self.sorted_order_col = sorted_order_col
        self.label_col = label_col
        self.exam_id_col = exam_id_col
        self.central_crop = central_crop
        self.iodine_dropout_p = iodine_dropout_p
        self.is_train = is_train

        aspect = img_w / float(img_h)
        if is_train:
            self.tf = transforms.Compose(
                [
                    RandomSharpnessBlur(p=0.35),
                    transforms.RandomResizedCrop(
                        (img_h, img_w),
                        scale=(0.76, 1.0),
                        ratio=(aspect * 0.90, aspect * 1.10),
                    ),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomApply(
                        [transforms.RandomAffine(degrees=22, translate=(0.05, 0.05), scale=(0.94, 1.06))],
                        p=0.55,
                    ),
                    transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.16, hue=0.015),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                    transforms.RandomErasing(p=0.15, scale=(0.02, 0.10)),
                ]
            )
        else:
            self.tf = transforms.Compose(
                [
                    transforms.Resize((img_h, img_w)),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.df)

    def _parse_list(self, val):
        if isinstance(val, (list, tuple)):
            return list(val)
        return json.loads(val)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        paths = self._parse_list(row[self.paths_col])
        mods = [int(m) for m in self._parse_list(row[self.modalities_col])]
        n = len(paths)

        if self.sorted_order_col in row and pd.notna(row[self.sorted_order_col]) and self.rel_times_col in row and pd.notna(row[self.rel_times_col]):
            sort_ord = self._parse_list(row[self.sorted_order_col])
            rel_times = self._parse_list(row[self.rel_times_col])
            if len(sort_ord) == n and len(rel_times) == n:
                paths = [paths[i] for i in sort_ord]
                mods = [mods[i] for i in sort_ord]
                taus = [float(t) for t in rel_times]
            else:
                taus = [i / max(1, n - 1) for i in range(n)]
        elif self.rel_times_col in row and pd.notna(row[self.rel_times_col]):
            rel_times = self._parse_list(row[self.rel_times_col])
            taus = [float(t) for t in rel_times] if len(rel_times) == n else [i / max(1, n - 1) for i in range(n)]
        else:
            taus = [i / max(1, n - 1) for i in range(n)]

        keep = list(range(n))
        if self.is_train and self.iodine_dropout_p > 0.0 and random.random() < self.iodine_dropout_p:
            non_io = [i for i in keep if mods[i] != 1]
            has_io = any(mods[i] == 1 for i in keep)
            if has_io and len(non_io) > 0:
                keep = non_io
        elif self.is_train and n == self.max_k and random.random() < 0.20:
            iodines = [i for i in keep if mods[i] == 1]
            cands = [i for i in keep if not (len(iodines) == 1 and i == iodines[0])]
            if cands:
                keep.remove(random.choice(cands))

        paths = [paths[i] for i in keep[: self.max_k]]
        mods = [mods[i] for i in keep[: self.max_k]]
        taus = [taus[i] for i in keep[: self.max_k]]

        if self.is_train:
            taus = sorted(float(np.clip(t + random.uniform(-0.02, 0.02), 0.0, 1.0)) for t in taus)

        imgs_t = torch.zeros((self.max_k, 3, self.img_h, self.img_w), dtype=torch.float32)
        mods_t = torch.zeros((self.max_k,), dtype=torch.long)
        mask_t = torch.zeros((self.max_k,), dtype=torch.bool)
        tau_t = torch.zeros((self.max_k,), dtype=torch.float32)
        dtau_t = torch.zeros((self.max_k,), dtype=torch.float32)

        for k, (path, mod, tau) in enumerate(zip(paths, mods, taus)):
            with Image.open(path) as im:
                im = im.convert("RGB")
                if self.central_crop:
                    im = apply_central_crop(im)
                imgs_t[k] = self.tf(im)
            mods_t[k] = max(0, min(2, int(mod)))
            mask_t[k] = True
            tau_t[k] = tau
            dtau_t[k] = 0.0 if k == 0 else max(0.0, tau - taus[k - 1])

        label = int(row[self.label_col]) if self.label_col in row and pd.notna(row[self.label_col]) else -1
        exam_id = str(row[self.exam_id_col]) if self.exam_id_col in row else str(idx)
        return {
            "images": imgs_t,
            "modalities": mods_t,
            "mask": mask_t,
            "taus": tau_t,
            "dtaus": dtau_t,
            "label": torch.tensor(label, dtype=torch.long),
            "exam_id": exam_id,
        }
