# -*- coding: utf-8 -*-
"""
Matched-seed ablation study for global-gated adaptive CDR-GWNet on Houston 2013.

The same five factors are tested in the Houston 2013, Houston 2018, and MUUFL
scripts: reliability-gated CDR, physical-scale graph wavelets, orientation
strips, urban conditional fusion, and bounded residual amplitudes.  The formal
model uses one dataset-level hard gate per branch and a one-sided RMS controller
that can attenuate a residual but never amplify it.

Six configurations are evaluated with identical preprocessing, optimizer,
epoch budget, EMA policy, and three matched random seeds:

1. full: all five factors;
2. no_cdr: CDR correction and discrepancy loss disabled;
3. no_wavelet: graph-wavelet residual disabled;
4. no_strip: orientation-strip residual disabled;
5. no_urban: urban conditional fusion and auxiliary loss disabled;
6. unbounded_residual: positive unbounded CDR/wavelet/strip amplitudes.

Every run trains one EMA model. TSLabel is used only for final evaluation.
Results are reported as mean ± sample standard deviation (ddof=1).
"""

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

categories = [
    "Healthy grass", "Stressed grass", "Synthetic grass", "Tree", "Soil",
    "Water", "Residential", "Commercial", "Road", "Highway",
    "Railway", "Parking lot 1", "Parking lot 2", "Tennis court", "Running track"
]
colors = [
    "#006400", "#008000", "#00FF00", "#008080", "#8B4513",
    "#0000FF", "#FFFF00", "#FFD700", "#808080", "#A9A9A9",
    "#696969", "#FFA500", "#FF8C00", "#FF0000", "#FF1493"
]
cmap = ListedColormap(["#000000"] + colors)

CLASS_NAMES = categories
CLASS_COLORS = colors

# zero-based ids
URBAN_IDS = [6, 7, 8, 9, 10, 11, 12]
FOCUS_IDS = [7, 8, 9, 11]  # Commercial, Road, Highway, Parking lot 1

ABLATION_ORDER = [
    "full", "no_cdr", "no_wavelet", "no_strip", "no_urban",
    "unbounded_residual",
]
ABLATION_CONFIGS = {
    "full": {
        "label": "Full global-gated adaptive CDR-GWNet",
        "disabled_factor": "None",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "residual_bounded": True,
    },
    "no_cdr": {
        "label": "w/o CDR correction",
        "disabled_factor": "Cross-modal discrepancy residual + regularizer",
        "cdr_enabled": False,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "residual_bounded": True,
    },
    "no_wavelet": {
        "label": "w/o graph-wavelet residual",
        "disabled_factor": "Metric graph-wavelet residual",
        "cdr_enabled": True,
        "wavelet_enabled": False,
        "strip_enabled": True,
        "urban_enabled": True,
        "residual_bounded": True,
    },
    "no_strip": {
        "label": "w/o orientation-strip residual",
        "disabled_factor": "Orientation-adaptive strip residual",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": False,
        "urban_enabled": True,
        "residual_bounded": True,
    },
    "no_urban": {
        "label": "w/o urban conditional branch",
        "disabled_factor": "Urban auxiliary loss + mass-preserving conditional fusion",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": False,
        "residual_bounded": True,
    },
    "unbounded_residual": {
        "label": "w/o bounded residual amplitudes",
        "disabled_factor": "Sigmoid upper bound on CDR/wavelet/strip amplitudes",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "residual_bounded": False,
    },
}


def configure_factor_ablation(args, name: str):
    """Return one isolated, predeclared ablation configuration."""
    if name not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation '{name}'. Choices: {ABLATION_ORDER}")
    config = ABLATION_CONFIGS[name]
    out = copy.deepcopy(args)
    out.ablation_variant = name
    out.ablation = "no_center"
    out.cdr_enabled = bool(config["cdr_enabled"])
    out.wavelet_enabled = bool(config["wavelet_enabled"])
    out.strip_enabled = bool(config["strip_enabled"])
    out.urban_enabled = bool(config["urban_enabled"])
    out.residual_bounded = bool(config["residual_bounded"])
    out.hetero_loss_w = float(args.hetero_loss_w) if out.cdr_enabled else 0.0
    out.urban_aux_w = float(args.urban_aux_w) if out.urban_enabled else 0.0
    return out


def parse_ablation_variants(value: str) -> List[str]:
    requested = [item.strip().lower() for item in str(value).split(",") if item.strip()]
    if not requested:
        return list(ABLATION_ORDER)
    unknown = [item for item in requested if item not in ABLATION_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown ablation variants: {unknown}; choices={ABLATION_ORDER}")
    return list(dict.fromkeys(requested))


# =========================
# Utilities
# =========================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def find_first_numeric_array(mat_dict: Dict) -> np.ndarray:
    candidates = []
    for k, v in mat_dict.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
            candidates.append((k, v))
    if not candidates:
        raise ValueError("No numeric ndarray found in .mat file")
    candidates.sort(key=lambda kv: (kv[1].ndim >= 2, kv[1].size), reverse=True)
    return np.asarray(candidates[0][1])



def load_mat_array(path: str) -> np.ndarray:
    return np.asarray(find_first_numeric_array(sio.loadmat(path)))



def ensure_hwc(x: np.ndarray) -> np.ndarray:
    """Return a 2-D raster stack in H x W x C order.

    The loader does not assume a particular MATLAB export convention. It treats
    the smallest plausible axis as the channel axis, then lets the subsequent
    spatial-shape checks reject ambiguous arrays rather than silently rotating
    a dataset.
    """
    x = np.asarray(x)
    if x.ndim == 2:
        return x[..., None]
    if x.ndim != 3:
        raise ValueError(f"Expected 2D/3D array, got {x.shape}")
    if x.shape[-1] <= x.shape[0] and x.shape[-1] <= x.shape[1]:
        return x
    if x.shape[0] <= x.shape[1] and x.shape[0] <= x.shape[2]:
        return np.transpose(x, (1, 2, 0))
    if x.shape[1] <= x.shape[0] and x.shape[1] <= x.shape[2]:
        return np.transpose(x, (0, 2, 1))
    return x

def load_houston_2013(data_root: str) -> Dict[str, np.ndarray]:
    paths = {
        "hsi": os.path.join(data_root, "HSI.mat"),
        "lidar": os.path.join(data_root, "LiDAR.mat"),
        "gt": os.path.join(data_root, "gt.mat"),
        "tr": os.path.join(data_root, "TRLabel.mat"),
        "ts": os.path.join(data_root, "TSLabel.mat"),
    }
    missing = [v for v in paths.values() if not os.path.exists(v)]
    if missing:
        raise FileNotFoundError(f"Missing files: {missing}")

    hsi = ensure_hwc(load_mat_array(paths["hsi"])).astype(np.float32)
    lidar = ensure_hwc(load_mat_array(paths["lidar"])).astype(np.float32)
    gt = load_mat_array(paths["gt"]).squeeze().astype(np.int64)
    tr = load_mat_array(paths["tr"]).squeeze().astype(np.int64)
    ts = load_mat_array(paths["ts"]).squeeze().astype(np.int64)

    if hsi.shape[:2] != lidar.shape[:2] or hsi.shape[:2] != gt.shape:
        raise ValueError(f"Spatial mismatch: HSI={hsi.shape}, LiDAR={lidar.shape}, gt={gt.shape}")
    return {"hsi": hsi, "lidar": lidar, "gt": gt, "tr": tr, "ts": ts}



def fit_standardize_train_only(x: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_pixels = x[train_mask > 0]
    mean = train_pixels.mean(axis=0, keepdims=True)
    std = train_pixels.std(axis=0, keepdims=True) + 1e-6
    out = (x - mean) / std
    return out.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)



def fit_pca_train_only(hsi_norm: np.ndarray, train_mask: np.ndarray, n_components: int) -> Tuple[np.ndarray, PCA]:
    train_pixels = hsi_norm[train_mask > 0]
    n_components = min(n_components, train_pixels.shape[1])
    pca = PCA(n_components=n_components, svd_solver="full", whiten=False)
    pca.fit(train_pixels)
    h, w, c = hsi_norm.shape
    flat = hsi_norm.reshape(-1, c)
    out = pca.transform(flat).reshape(h, w, n_components)
    return out.astype(np.float32), pca



def mask_to_coords_labels(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(mask > 0)
    labels = mask[mask > 0] - 1
    return coords.astype(np.int64), labels.astype(np.int64)



def stratified_train_val_split(tr_label: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    coords, labels = mask_to_coords_labels(tr_label)
    if val_ratio <= 0.0:
        return tr_label.copy(), np.zeros_like(tr_label, dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, va_idx = next(splitter.split(coords, labels))
    train_mask = np.zeros_like(tr_label, dtype=np.int64)
    val_mask = np.zeros_like(tr_label, dtype=np.int64)
    train_mask[coords[tr_idx, 0], coords[tr_idx, 1]] = labels[tr_idx] + 1
    val_mask[coords[va_idx, 0], coords[va_idx, 1]] = labels[va_idx] + 1
    return train_mask, val_mask



def classwise_spatial_train_val_split(
    tr_label: np.ndarray,
    val_ratio: float,
    block_size: int,
    seed: int,
    min_train_per_class: int = 16,
    min_val_per_class: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a block-disjoint diagnostic split from TRLabel only.

    A class is assigned to validation in whole spatial blocks. The function
    never falls back to a random pixel split: if a requested block split cannot
    retain the minimum class support, it stops with a transparent error so that
    the block size or validation ratio can be revised.
    """
    if not (0.0 < val_ratio < 1.0):
        if val_ratio == 0.0:
            return tr_label.copy(), np.zeros_like(tr_label, dtype=np.int64)
        raise ValueError('val_ratio must be in [0, 1).')
    if int(block_size) < 2:
        raise ValueError('block_size must be at least 2 for spatial validation.')

    coords, labels = mask_to_coords_labels(tr_label)
    rng = np.random.RandomState(seed)
    train_mask = np.zeros_like(tr_label, dtype=np.int64)
    val_mask = np.zeros_like(tr_label, dtype=np.int64)
    num_classes = int(labels.max()) + 1

    for cls in range(num_classes):
        cls_all = np.where(labels == cls)[0]
        n_cls = len(cls_all)
        if n_cls < (min_train_per_class + min_val_per_class):
            raise ValueError(
                f'Class {cls + 1} has {n_cls} TRLabel samples, insufficient for '
                f'a block-disjoint split with min_train={min_train_per_class} and min_val={min_val_per_class}.'
            )
        target_val = int(round(n_cls * val_ratio))
        target_val = min(max(target_val, min_val_per_class), n_cls - min_train_per_class)
        blocks: Dict[Tuple[int, int], List[int]] = {}
        for idx in cls_all:
            y, x = coords[idx]
            blocks.setdefault((int(y // block_size), int(x // block_size)), []).append(int(idx))
        keys = list(blocks)
        rng.shuffle(keys)
        selected: List[int] = []
        for key in keys:
            candidate = selected + blocks[key]
            remaining = n_cls - len(candidate)
            if remaining < min_train_per_class:
                continue
            if len(selected) < target_val or abs(len(candidate) - target_val) < abs(len(selected) - target_val):
                selected = candidate
        selected = sorted(set(selected))
        if len(selected) < min_val_per_class or (n_cls - len(selected)) < min_train_per_class:
            raise ValueError(
                f'Unable to form a valid block-disjoint split for class {cls + 1}; '
                'reduce --block-size or --cv-val-ratio. Random fallback is intentionally disabled.'
            )
        selected_set = set(selected)
        tr_idx = [i for i in cls_all.tolist() if i not in selected_set]
        va_idx = selected
        train_mask[coords[tr_idx, 0], coords[tr_idx, 1]] = cls + 1
        val_mask[coords[va_idx, 0], coords[va_idx, 1]] = cls + 1

    return train_mask, val_mask

def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)



def compute_subset_class_weights(labels: np.ndarray, class_ids: Sequence[int]) -> torch.Tensor:
    subset = np.asarray(class_ids, dtype=np.int64)
    remap = {cls: i for i, cls in enumerate(subset.tolist())}
    sub_labels = np.array([remap[y] for y in labels if y in remap], dtype=np.int64)
    if len(sub_labels) == 0:
        return torch.ones(len(subset), dtype=torch.float32)
    counts = np.bincount(sub_labels, minlength=len(subset)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)




class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k=3, s=1, p=1, groups: int = 1, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rnd = keep_prob + torch.rand(shape, device=x.device, dtype=x.dtype)
        rnd.floor_()
        return x * rnd / keep_prob


def bounded_logit(initial: float, maximum: float) -> float:
    """Map an initial residual strength to the unconstrained sigmoid parameter."""
    if maximum <= 0.0:
        raise ValueError("A bounded residual maximum must be positive.")
    ratio = min(max(float(initial) / float(maximum), 1e-5), 1.0 - 1e-5)
    return math.log(ratio / (1.0 - ratio))


class SpectralSelectionConv(nn.Module):
    def __init__(self, channels: int, groups: int = 8, reduction: int = 4):
        super().__init__()
        groups = groups if channels % groups == 0 else 1
        hidden = max(channels // reduction, 16)
        self.pre = ConvBNAct(channels, channels, k=1, p=0, groups=groups)
        self.dw = ConvBNAct(channels, channels, k=3, p=1, groups=channels)
        self.post = ConvBNAct(channels, channels, k=1, p=0, groups=groups, act=False)
        self.center_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        center = x[:, :, h // 2, w // 2]
        c_gate = self.center_mlp(center).view(b, c, 1, 1)
        s_gate = self.spatial_gate(x.mean(dim=1, keepdim=True))
        y = self.post(self.dw(self.pre(x)))
        y = y * c_gate * s_gate
        return self.act(self.norm(x + y))


class CenterGuidedScanBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.row_conv = nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.col_conv = nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.mix = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.center_gate = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )
        self.ctx_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.drop_path = DropPath(dropout)

    def scan_seq(self, seq: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        fwd = conv(seq)
        bwd = torch.flip(conv(torch.flip(seq, dims=[-1])), dims=[-1])
        return 0.5 * (fwd + bwd)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x0 = self.norm(x)
        row_seq = x0.reshape(b, c, h * w)
        col_seq = x0.permute(0, 1, 3, 2).contiguous().reshape(b, c, h * w)
        row_feat = self.scan_seq(row_seq, self.row_conv).reshape(b, c, h, w)
        col_feat = self.scan_seq(col_seq, self.col_conv).reshape(b, c, w, h).permute(0, 1, 3, 2).contiguous()
        center = x0[:, :, h // 2, w // 2]
        center_gate = self.center_gate(center).view(b, c, 1, 1)
        ctx = self.ctx_gate(context)
        y = self.mix((row_feat + col_feat) * center_gate * ctx)
        return x + self.drop_path(y)



class LiDARReliefStem(nn.Module):
    def __init__(self, out_ch: int):
        super().__init__()
        self.register_buffer(
            "sobel_x",
            torch.tensor([[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]], dtype=torch.float32),
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor([[[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]], dtype=torch.float32),
        )
        self.register_buffer(
            "lap",
            torch.tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]], dtype=torch.float32),
        )
        self.net = nn.Sequential(
            ConvBNAct(4, out_ch // 2, k=3, p=1),
            ConvBNAct(out_ch // 2, out_ch, k=3, p=1),
        )

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        dx = F.conv2d(lidar, self.sobel_x, padding=1)
        dy = F.conv2d(lidar, self.sobel_y, padding=1)
        lap = F.conv2d(lidar, self.lap, padding=1)
        feat = torch.cat([lidar, dx, dy, lap], dim=1)
        return self.net(feat)


class PlainLiDARStem(nn.Module):
    """Ablation stem: uses raw LiDAR only, without Sobel/Laplacian relief channels."""
    def __init__(self, out_ch: int):
        super().__init__()
        mid = max(8, out_ch // 2)
        self.net = nn.Sequential(
            ConvBNAct(1, mid, k=3, p=1),
            ConvBNAct(mid, out_ch, k=3, p=1),
        )

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        return self.net(lidar)

class HSIStem(nn.Module):
    def __init__(self, in_hsi: int, in_pca: int, base_ch: int, drop_path: float = 0.0):
        super().__init__()
        self.raw_proj = ConvBNAct(in_hsi, base_ch, k=1, p=0)
        self.pca_proj = ConvBNAct(in_pca, base_ch, k=1, p=0)
        self.raw_block = SpectralSelectionConv(base_ch)
        self.scan = CenterGuidedScanBlock(base_ch, dropout=drop_path)

    def forward(self, raw_hsi: torch.Tensor, pca_hsi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.raw_block(self.raw_proj(raw_hsi))
        pca = self.scan(self.pca_proj(pca_hsi), raw)
        return raw, pca


class PlainHSIStem(nn.Module):
    """Main-model HSI stem: removes center-guided scan while preserving output width.

    The previous full model used SpectralSelectionConv plus CenterGuidedScanBlock.
    The current main model uses two lightweight local residual branches for raw HSI
    and PCA-reduced HSI. This corresponds to the best observed single ablation
    variant, no_center, and avoids over-constraining the HSI representation by the
    patch center pixel.
    """
    def __init__(self, in_hsi: int, in_pca: int, base_ch: int):
        super().__init__()
        self.raw_proj = ConvBNAct(in_hsi, base_ch, k=1, p=0)
        self.pca_proj = ConvBNAct(in_pca, base_ch, k=1, p=0)
        self.raw_local = nn.Sequential(
            ConvBNAct(base_ch, base_ch, k=3, p=1, groups=base_ch),
            ConvBNAct(base_ch, base_ch, k=1, p=0, act=False),
            nn.GELU(),
        )
        self.pca_local = nn.Sequential(
            ConvBNAct(base_ch, base_ch, k=3, p=1, groups=base_ch),
            ConvBNAct(base_ch, base_ch, k=1, p=0, act=False),
            nn.GELU(),
        )

    def forward(self, raw_hsi: torch.Tensor, pca_hsi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.raw_local(self.raw_proj(raw_hsi))
        pca = self.pca_local(self.pca_proj(pca_hsi))
        return raw, pca

@dataclass
class EvalResult:
    oa: float
    aa: float
    kappa: float
    per_class_acc: np.ndarray
    conf_mat: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if not torch.is_floating_point(v):
                v.copy_(msd[k])
            else:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)



def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> EvalResult:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    oa = (y_true == y_pred).mean()
    per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    aa = per_class.mean()
    kappa = cohen_kappa_score(y_true, y_pred, labels=np.arange(num_classes))
    return EvalResult(float(oa), float(aa), float(kappa), per_class, cm, y_true, y_pred)



def class_group_mean(per_class_acc: np.ndarray, class_ids: Sequence[int]) -> float:
    ids = [i for i in class_ids if 0 <= i < len(per_class_acc)]
    if not ids:
        return 0.0
    return float(np.mean(per_class_acc[ids]))


def parse_fraction_list(value: str, default: Sequence[float]) -> List[float]:
    """Parse a comma-separated list of snapshot fractions in (0, 1]."""
    if value is None or str(value).strip() == "":
        return list(default)
    out: List[float] = []
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        f = float(token)
        if not (0.0 < f <= 1.0):
            raise ValueError(f"Snapshot fraction must be in (0, 1], got {f}")
        out.append(f)
    if not out:
        out = list(default)
    return sorted(set(out))

@dataclass
class TrainArtifacts:
    best_epoch: int
    best_score: float
    best_val: EvalResult
    snapshot_states: List[Dict[str, torch.Tensor]]



def remap_subset_targets(labels: torch.Tensor, class_ids: Sequence[int]) -> torch.Tensor:
    lut = torch.full((int(max(class_ids)) + 1,), -1, dtype=torch.long, device=labels.device)
    for i, cls in enumerate(class_ids):
        lut[cls] = i
    return lut[labels]



def compute_train_loss(
    logits: torch.Tensor,
    urban_logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor,
    urban_class_weights: torch.Tensor,
    label_smoothing: float,
    urban_aux_w: float,
    focus_boost: float,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, weight=class_weights, reduction="none", label_smoothing=label_smoothing)
    focus_mask = torch.zeros_like(labels, dtype=torch.bool)
    for cls in FOCUS_IDS:
        focus_mask = focus_mask | (labels == cls)
    sample_mult = torch.ones_like(ce)
    sample_mult[focus_mask] = sample_mult[focus_mask] * (1.0 + focus_boost)

    # Mild class-specific correction inherited from the tuned full model.
    # It targets persistent Houston bottleneck classes without using TSLabel.
    # zero-based ids: Healthy grass=0, Highway=9, Parking lot 2=12.
    # When focus_boost is disabled, this correction is also disabled, so
    # the no_urban_loss variant remains a clean loss-ablation setting.
    if focus_boost > 0.0:
        sample_mult[labels == 9] = sample_mult[labels == 9] * 1.25
        sample_mult[labels == 0] = sample_mult[labels == 0] * 1.10
        sample_mult[labels == 12] = sample_mult[labels == 12] * 1.08

    loss_main = (ce * sample_mult).mean()

    urban_mask = torch.zeros_like(labels, dtype=torch.bool)
    for cls in URBAN_IDS:
        urban_mask = urban_mask | (labels == cls)

    if urban_mask.any() and urban_aux_w > 0.0:
        urban_targets = remap_subset_targets(labels[urban_mask], URBAN_IDS)
        loss_urban = F.cross_entropy(
            urban_logits[urban_mask],
            urban_targets,
            weight=urban_class_weights,
            reduction="mean",
            label_smoothing=max(0.0, label_smoothing * 0.5),
        )
        return loss_main + urban_aux_w * loss_urban
    return loss_main

def save_map_like_demo(img2d: np.ndarray, title: str, path: str, colors: Sequence[str] = colors, class_names: Sequence[str] = categories) -> None:
    fig, ax = plt.subplots(figsize=(18, 4.8))
    ax.imshow(img2d, cmap=cmap, vmin=0, vmax=len(colors))
    ax.set_title(title, fontsize=16)
    ax.axis("off")
    handles = [Patch(facecolor=colors[i], edgecolor="k", label=class_names[i]) for i in range(len(class_names) - 1, -1, -1)]
    labels = [class_names[i] for i in range(len(class_names) - 1, -1, -1)]
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=10)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def save_map_pair(
    left_img: np.ndarray,
    right_img: np.ndarray,
    left_title: str,
    right_title: str,
    path: str,
    colors: Sequence[str] = colors,
    class_names: Sequence[str] = categories,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(16, 7.8))
    axes[0].imshow(left_img, cmap=cmap, vmin=0, vmax=len(colors))
    axes[0].set_title(left_title, fontsize=14)
    axes[0].axis("off")
    axes[1].imshow(right_img, cmap=cmap, vmin=0, vmax=len(colors))
    axes[1].set_title(right_title, fontsize=14)
    axes[1].axis("off")
    handles = [Patch(facecolor=colors[i], edgecolor="k", label=class_names[i]) for i in range(len(class_names) - 1, -1, -1)]
    labels = [class_names[i] for i in range(len(class_names) - 1, -1, -1)]
    axes[1].legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_per_class_bar(
    per_class: np.ndarray,
    class_names: Sequence[str],
    out_png: str,
    title: str,
    colors: Sequence[str] = colors,
) -> None:
    x = np.arange(1, len(per_class) + 1)
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.bar(x, per_class, color=list(colors)[: len(per_class)])
    ax.set_xlabel("Class")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    for xi, yi in zip(x, per_class):
        ax.text(xi, min(0.985, yi + 0.015), f"{yi:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_mean_std(
    mean_pc: np.ndarray,
    std_pc: np.ndarray,
    class_names: Sequence[str],
    out_png: str,
    title: str,
    colors: Sequence[str] = colors,
) -> None:
    x = np.arange(1, len(mean_pc) + 1)
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    ax.bar(x, mean_pc, color=list(colors)[: len(mean_pc)])
    ax.errorbar(x, mean_pc, yerr=std_pc, fmt="none", capsize=4, ecolor="black", elinewidth=1.0)
    ax.set_xlabel("Class")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    for xi, m, s in zip(x, mean_pc, std_pc):
        ax.text(xi, min(0.985, m + s + 0.015), f"{m:.2f}±{s:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_result_image(shape_hw: Tuple[int, int], coords: np.ndarray, zero_based_pred: np.ndarray) -> np.ndarray:
    out = np.zeros(shape_hw, dtype=np.uint8)
    if len(coords) > 0:
        out[coords[:, 0], coords[:, 1]] = zero_based_pred.astype(np.uint8) + 1
    return out


def save_run_artifacts(
    run_dir: str,
    gt: np.ndarray,
    ts_label: np.ndarray,
    full_coords: np.ndarray,
    full_pred: np.ndarray,
    test_coords: np.ndarray,
    test_pred: np.ndarray,
    per_class: np.ndarray,
) -> Dict[str, str]:
    os.makedirs(run_dir, exist_ok=True)
    gt_path = os.path.join(run_dir, "ground_truth_all_labels.png")
    gt_test_path = os.path.join(run_dir, "ground_truth_test_labels.png")
    pred_full_path = os.path.join(run_dir, "prediction_all_labels.png")
    pred_test_path = os.path.join(run_dir, "prediction_test_labels.png")
    pair_full_path = os.path.join(run_dir, "map_pair_all_labels.png")
    pair_test_path = os.path.join(run_dir, "map_pair_test_labels.png")
    per_class_path = os.path.join(run_dir, "per_class_accuracy.png")

    pred_full_img = build_result_image(gt.shape, full_coords, full_pred)
    pred_test_img = build_result_image(gt.shape, test_coords, test_pred)

    save_map_like_demo(gt.astype(np.uint8), "Ground Truth Land-cover Map (All Labeled Pixels)", gt_path, CLASS_COLORS, CLASS_NAMES)
    save_map_like_demo(ts_label.astype(np.uint8), "Ground Truth Land-cover Map (Official Test Pixels)", gt_test_path, CLASS_COLORS, CLASS_NAMES)
    save_map_like_demo(pred_full_img, "Predicted Land-cover Classification Map (All Labeled Pixels)", pred_full_path, CLASS_COLORS, CLASS_NAMES)
    save_map_like_demo(pred_test_img, "Predicted Land-cover Classification Map (Official Test Pixels)", pred_test_path, CLASS_COLORS, CLASS_NAMES)
    save_map_pair(gt.astype(np.uint8), pred_full_img, "Ground Truth Land-cover Map (All Labeled Pixels)", "Predicted Land-cover Classification Map (All Labeled Pixels)", pair_full_path, CLASS_COLORS, CLASS_NAMES)
    save_map_pair(ts_label.astype(np.uint8), pred_test_img, "Ground Truth Land-cover Map (Official Test Pixels)", "Predicted Land-cover Classification Map (Official Test Pixels)", pair_test_path, CLASS_COLORS, CLASS_NAMES)
    plot_per_class_bar(per_class, CLASS_NAMES[: len(per_class)], per_class_path, "Land-cover Classification Accuracy", CLASS_COLORS[: len(per_class)])

    per_class_csv = os.path.join(run_dir, "per_class_accuracy.csv")
    with open(per_class_csv, "w", encoding="utf-8") as f:
        f.write("class_id,class_name,accuracy\n")
        for i, acc in enumerate(per_class):
            f.write(f"{i + 1},{CLASS_NAMES[i]},{acc:.6f}\n")

    return {
        "gt_all": gt_path,
        "gt_test": gt_test_path,
        "pred_all": pred_full_path,
        "pred_test": pred_test_path,
        "pair_all": pair_full_path,
        "pair_test": pair_test_path,
        "per_class_bar": per_class_path,
        "per_class_csv": per_class_csv,
    }


# =========================
# Robust artifact export helpers
# =========================


def _hex_to_rgb_uint8(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.strip()
    if h.startswith("#"):
        h = h[1:]
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


DIRECT_PALETTE_RGB = np.array([[0, 0, 0]] + [list(_hex_to_rgb_uint8(c)) for c in colors], dtype=np.uint8)


def label_map_to_rgb_direct(label_img: np.ndarray) -> np.ndarray:
    """Map integer labels to exact RGB colors without matplotlib interpolation.

    Label 0 is black background. Label 1..15 follow the user-specified Houston
    palette exactly. This avoids blurred or shifted colors in saved maps.
    """
    label_img = np.asarray(label_img)
    rgb = np.zeros(label_img.shape + (3,), dtype=np.uint8)
    valid = (label_img >= 0) & (label_img < len(DIRECT_PALETTE_RGB))
    rgb[valid] = DIRECT_PALETTE_RGB[label_img[valid].astype(np.int64)]
    return rgb


def save_rgb_label_map(
    label_img: np.ndarray,
    title: str,
    path: str,
    with_legend: bool = False,
    figsize: Tuple[float, float] = (18.0, 4.8),
    dpi: int = 300,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(label_map_to_rgb_direct(label_img), interpolation="nearest")
    ax.set_title(title, fontsize=16)
    ax.axis("off")
    if with_legend:
        handles = [Patch(facecolor=colors[i], edgecolor="k", label=categories[i]) for i in range(len(categories) - 1, -1, -1)]
        labels = [categories[i] for i in range(len(categories) - 1, -1, -1)]
        ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    plt.tight_layout(pad=0.25)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def save_rgb_map_pair(
    gt_img: np.ndarray,
    pred_img: np.ndarray,
    left_title: str,
    right_title: str,
    path: str,
    with_legend: bool = False,
    dpi: int = 300,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(18.0, 7.4))
    axes[0].imshow(label_map_to_rgb_direct(gt_img), interpolation="nearest")
    axes[0].set_title(left_title, fontsize=16)
    axes[0].axis("off")
    axes[1].imshow(label_map_to_rgb_direct(pred_img), interpolation="nearest")
    axes[1].set_title(right_title, fontsize=16)
    axes[1].axis("off")
    if with_legend:
        handles = [Patch(facecolor=colors[i], edgecolor="k", label=categories[i]) for i in range(len(categories) - 1, -1, -1)]
        labels = [categories[i] for i in range(len(categories) - 1, -1, -1)]
        axes[1].legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    plt.tight_layout(pad=0.25)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def save_confusion_matrix_artifacts(cm: np.ndarray, out_png: str, out_csv: str, normalize: bool = True) -> None:
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cm = np.asarray(cm)
    denom = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_plot = cm / denom if normalize else cm

    fig, ax = plt.subplots(figsize=(9.2, 8.0))
    im = ax.imshow(cm_plot, interpolation="nearest", vmin=0.0 if normalize else None, vmax=1.0 if normalize else None)
    ax.set_title("Normalized confusion matrix" if normalize else "Confusion matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels([str(i + 1) for i in range(len(CLASS_NAMES))], rotation=0)
    ax.set_yticklabels([str(i + 1) for i in range(len(CLASS_NAMES))])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("true_class," + ",".join([f"pred_{i+1}" for i in range(cm.shape[1])]) + "\n")
        for i in range(cm.shape[0]):
            f.write(f"{i+1}," + ",".join(str(int(v)) for v in cm[i]) + "\n")


def save_run_test_artifacts(
    run_dir: str,
    gt: np.ndarray,
    ts_label: np.ndarray,
    test_coords: np.ndarray,
    test_pred: np.ndarray,
    eval_result: EvalResult,
    run_id: int,
    dpi: int = 300,
) -> Dict[str, str]:
    """Save all lightweight official-test artifacts immediately after Stage C.

    This happens before optional all-labeled-pixel inference, so the user gets
    maps and data even if the all-labeled map is skipped or interrupted.
    """
    os.makedirs(run_dir, exist_ok=True)
    pred_test_img = build_result_image(ts_label.shape, test_coords, test_pred)

    paths: Dict[str, str] = {}
    paths["gt_test_png"] = os.path.join(run_dir, "ground_truth_test_labels.png")
    paths["pred_test_png"] = os.path.join(run_dir, "prediction_test_labels.png")
    paths["pair_test_png"] = os.path.join(run_dir, "map_pair_test_labels.png")
    paths["pair_test_legend_png"] = os.path.join(run_dir, "map_pair_test_labels_with_legend.png")
    paths["per_class_png"] = os.path.join(run_dir, "per_class_accuracy.png")
    paths["confusion_png"] = os.path.join(run_dir, "confusion_matrix_normalized.png")
    paths["confusion_csv"] = os.path.join(run_dir, "confusion_matrix.csv")
    paths["per_class_csv"] = os.path.join(run_dir, "per_class_accuracy.csv")
    paths["metrics_json"] = os.path.join(run_dir, "run_metrics.json")
    paths["metrics_csv"] = os.path.join(run_dir, "run_metrics.csv")
    paths["test_pred_map_npy"] = os.path.join(run_dir, "prediction_test_labels_map.npy")
    paths["test_pred_zero_based_npy"] = os.path.join(run_dir, "prediction_test_zero_based.npy")
    paths["test_coords_npy"] = os.path.join(run_dir, "test_coords.npy")
    paths["test_pred_mat"] = os.path.join(run_dir, "prediction_test_labels.mat")
    paths["artifact_index"] = os.path.join(run_dir, "artifact_index.txt")

    save_rgb_label_map(ts_label.astype(np.uint8), "Ground Truth (Official Test Pixels)", paths["gt_test_png"], with_legend=True, dpi=dpi)
    save_rgb_label_map(pred_test_img, f"Prediction on Official Test Pixels (Run {run_id})", paths["pred_test_png"], with_legend=True, dpi=dpi)
    save_rgb_map_pair(ts_label.astype(np.uint8), pred_test_img, "Ground Truth (Official Test Pixels)", f"Classification Result (Run {run_id})", paths["pair_test_png"], with_legend=False, dpi=dpi)
    save_rgb_map_pair(ts_label.astype(np.uint8), pred_test_img, "Ground Truth (Official Test Pixels)", f"Classification Result (Run {run_id})", paths["pair_test_legend_png"], with_legend=True, dpi=dpi)
    plot_per_class_bar(eval_result.per_class_acc, CLASS_NAMES[: len(eval_result.per_class_acc)], paths["per_class_png"], f"Per-class Accuracy (Run {run_id})", CLASS_COLORS[: len(eval_result.per_class_acc)])
    save_confusion_matrix_artifacts(eval_result.conf_mat, paths["confusion_png"], paths["confusion_csv"], normalize=True)

    np.save(paths["test_pred_map_npy"], pred_test_img)
    np.save(paths["test_pred_zero_based_npy"], test_pred.astype(np.int64))
    np.save(paths["test_coords_npy"], test_coords.astype(np.int64))
    sio.savemat(paths["test_pred_mat"], {
        "prediction_test_labels_map": pred_test_img.astype(np.uint8),
        "prediction_test_zero_based": test_pred.astype(np.int64),
        "test_coords": test_coords.astype(np.int64),
        "ts_label": ts_label.astype(np.int64),
    })

    with open(paths["per_class_csv"], "w", encoding="utf-8") as f:
        f.write("class_id,class_name,accuracy\n")
        for i, acc in enumerate(eval_result.per_class_acc):
            f.write(f"{i + 1},{CLASS_NAMES[i]},{acc:.8f}\n")

    metrics = {
        "run_id": int(run_id),
        "OA": float(eval_result.oa),
        "AA": float(eval_result.aa),
        "Kappa": float(eval_result.kappa),
        "focus4": float(class_group_mean(eval_result.per_class_acc, FOCUS_IDS)),
        "urban7": float(class_group_mean(eval_result.per_class_acc, URBAN_IDS)),
        "per_class_accuracy": {CLASS_NAMES[i]: float(eval_result.per_class_acc[i]) for i in range(len(eval_result.per_class_acc))},
    }
    with open(paths["metrics_json"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(paths["metrics_csv"], "w", encoding="utf-8") as f:
        f.write("metric,value\n")
        f.write(f"OA,{eval_result.oa:.8f}\n")
        f.write(f"AA,{eval_result.aa:.8f}\n")
        f.write(f"Kappa,{eval_result.kappa:.8f}\n")
        f.write(f"focus4,{metrics['focus4']:.8f}\n")
        f.write(f"urban7,{metrics['urban7']:.8f}\n")

    with open(paths["artifact_index"], "w", encoding="utf-8") as f:
        f.write(f"Run {run_id} artifact index\n")
        f.write(f"run_dir={os.path.abspath(run_dir)}\n")
        for k, v in sorted(paths.items()):
            f.write(f"{k}: {os.path.abspath(v)}\n")
    return paths


def save_all_labeled_artifacts(
    run_dir: str,
    gt: np.ndarray,
    full_coords: np.ndarray,
    full_pred: np.ndarray,
    run_id: int,
    dpi: int = 300,
) -> Dict[str, str]:
    """Save optional prediction map over all labeled pixels in gt."""
    os.makedirs(run_dir, exist_ok=True)
    pred_full_img = build_result_image(gt.shape, full_coords, full_pred)
    paths: Dict[str, str] = {}
    paths["gt_all_png"] = os.path.join(run_dir, "ground_truth_all_labels.png")
    paths["pred_all_png"] = os.path.join(run_dir, "prediction_all_labels.png")
    paths["pair_all_png"] = os.path.join(run_dir, "map_pair_all_labels.png")
    paths["pair_all_legend_png"] = os.path.join(run_dir, "map_pair_all_labels_with_legend.png")
    paths["pred_all_map_npy"] = os.path.join(run_dir, "prediction_all_labels_map.npy")
    paths["pred_all_zero_based_npy"] = os.path.join(run_dir, "prediction_all_zero_based.npy")
    paths["full_coords_npy"] = os.path.join(run_dir, "all_labeled_coords.npy")
    paths["pred_all_mat"] = os.path.join(run_dir, "prediction_all_labels.mat")

    save_rgb_label_map(gt.astype(np.uint8), "Ground Truth (All Labeled Pixels)", paths["gt_all_png"], with_legend=True, dpi=dpi)
    save_rgb_label_map(pred_full_img, f"Prediction on All Labeled Pixels (Run {run_id})", paths["pred_all_png"], with_legend=True, dpi=dpi)
    save_rgb_map_pair(gt.astype(np.uint8), pred_full_img, "Ground Truth (All Labeled Pixels)", f"Classification Result on All Labeled Pixels (Run {run_id})", paths["pair_all_png"], with_legend=False, dpi=dpi)
    save_rgb_map_pair(gt.astype(np.uint8), pred_full_img, "Ground Truth (All Labeled Pixels)", f"Classification Result on All Labeled Pixels (Run {run_id})", paths["pair_all_legend_png"], with_legend=True, dpi=dpi)

    np.save(paths["pred_all_map_npy"], pred_full_img)
    np.save(paths["pred_all_zero_based_npy"], full_pred.astype(np.int64))
    np.save(paths["full_coords_npy"], full_coords.astype(np.int64))
    sio.savemat(paths["pred_all_mat"], {
        "prediction_all_labels_map": pred_full_img.astype(np.uint8),
        "prediction_all_zero_based": full_pred.astype(np.int64),
        "all_labeled_coords": full_coords.astype(np.int64),
        "gt": gt.astype(np.int64),
    })
    return paths


def summarize_runs(run_results: List[Dict], summary_dir: str) -> Dict[str, np.ndarray]:
    os.makedirs(summary_dir, exist_ok=True)
    oa = np.array([r["oa"] for r in run_results], dtype=np.float64)
    aa = np.array([r["aa"] for r in run_results], dtype=np.float64)
    kappa = np.array([r["kappa"] for r in run_results], dtype=np.float64)
    per_class = np.stack([r["per_class"] for r in run_results], axis=0)

    ddof = 1 if len(run_results) > 1 else 0
    mean_pc = per_class.mean(axis=0)
    std_pc = per_class.std(axis=0, ddof=ddof)

    summary = {
        "OA_mean": float(oa.mean()),
        "OA_std": float(oa.std(ddof=ddof)),
        "AA_mean": float(aa.mean()),
        "AA_std": float(aa.std(ddof=ddof)),
        "Kappa_mean": float(kappa.mean()),
        "Kappa_std": float(kappa.std(ddof=ddof)),
        "per_class_mean": mean_pc.tolist(),
        "per_class_std": std_pc.tolist(),
        "dispersion": "sample standard deviation (ddof=1)" if ddof == 1 else "zero for one run",
    }

    with open(os.path.join(summary_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(os.path.join(summary_dir, "summary_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"OA    = {summary['OA_mean']:.4f} ± {summary['OA_std']:.4f}\n")
        f.write(f"AA    = {summary['AA_mean']:.4f} ± {summary['AA_std']:.4f}\n")
        f.write(f"Kappa = {summary['Kappa_mean']:.4f} ± {summary['Kappa_std']:.4f}\n")
        f.write("Per-class mean ± sample std\n")
        for i in range(len(mean_pc)):
            f.write(f"{i + 1:02d}. {CLASS_NAMES[i]:<18s} : {mean_pc[i]:.4f} ± {std_pc[i]:.4f}\n")

    with open(os.path.join(summary_dir, "per_class_overall.csv"), "w", encoding="utf-8") as f:
        f.write("class_id,class_name,mean,sample_std\n")
        for i in range(len(mean_pc)):
            f.write(f"{i + 1},{CLASS_NAMES[i]},{mean_pc[i]:.6f},{std_pc[i]:.6f}\n")

    plot_per_class_mean_std(
        mean_pc,
        std_pc,
        CLASS_NAMES[: len(mean_pc)],
        os.path.join(summary_dir, "per_class_mean_std.png"),
        "Land-cover Classification Accuracy Mean ± Std over Runs",
        CLASS_COLORS[: len(mean_pc)],
    )

    best_idx = int(np.argmax(oa))
    best_run_dir = run_results[best_idx]["run_dir"]
    best_pair_test = os.path.join(best_run_dir, "map_pair_test_labels.png")
    if os.path.exists(best_pair_test):
        shutil.copyfile(best_pair_test, os.path.join(summary_dir, "best_run_map_pair_test_labels.png"))

    return {
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "mean_pc": mean_pc,
        "std_pc": std_pc,
        "ddof": ddof,
        "best_idx": best_idx,
    }


def save_ablation_comparison(
    all_results: Dict[str, List[Dict]],
    output_dir: str,
) -> List[Dict[str, object]]:
    """Save paper-ready aggregate and per-class ablation tables."""
    os.makedirs(output_dir, exist_ok=True)
    ddof = 1
    full_oa = (
        np.asarray([item["oa"] for item in all_results["full"]], dtype=np.float64)
        if "full" in all_results
        else None
    )
    rows: List[Dict[str, object]] = []
    for name, results in all_results.items():
        oa = np.asarray([item["oa"] for item in results], dtype=np.float64)
        aa = np.asarray([item["aa"] for item in results], dtype=np.float64)
        kappa = np.asarray([item["kappa"] for item in results], dtype=np.float64)
        focus = np.asarray([item["focus4"] for item in results], dtype=np.float64)
        urban = np.asarray([item["urban7"] for item in results], dtype=np.float64)
        paired_oa_drop = full_oa - oa if full_oa is not None else None
        row = {
            "variant": name,
            "label": ABLATION_CONFIGS[name]["label"],
            "disabled_factor": ABLATION_CONFIGS[name]["disabled_factor"],
            "runs": len(results),
            "OA_mean": float(oa.mean()),
            "OA_std": float(oa.std(ddof=ddof)),
            "AA_mean": float(aa.mean()),
            "AA_std": float(aa.std(ddof=ddof)),
            "Kappa_mean": float(kappa.mean()),
            "Kappa_std": float(kappa.std(ddof=ddof)),
            "focus4_mean": float(focus.mean()),
            "focus4_std": float(focus.std(ddof=ddof)),
            "urban7_mean": float(urban.mean()),
            "urban7_std": float(urban.std(ddof=ddof)),
            "OA_drop_vs_full": float(paired_oa_drop.mean()) if paired_oa_drop is not None else None,
            "OA_drop_std": float(paired_oa_drop.std(ddof=ddof)) if paired_oa_drop is not None else None,
        }
        rows.append(row)

    with open(os.path.join(output_dir, "ablation_comparison.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "method": "Global-gated adaptive CDR-GWNet",
                "dataset": "Houston 2013",
                "reporting": "mean ± sample standard deviation over three matched seeds",
                "rows": rows,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    with open(os.path.join(output_dir, "ablation_comparison.csv"), "w", encoding="utf-8") as handle:
        handle.write(
            "variant,label,disabled_factor,runs,"
            "OA_mean,OA_sample_std,AA_mean,AA_sample_std,"
            "Kappa_mean,Kappa_sample_std,focus4_mean,focus4_sample_std,"
            "urban7_mean,urban7_sample_std,OA_drop_vs_full,OA_drop_sample_std\n"
        )
        for row in rows:
            drop_csv = (
                ""
                if row["OA_drop_vs_full"] is None
                else f"{float(row['OA_drop_vs_full']):.6f}"
            )
            drop_std_csv = (
                ""
                if row["OA_drop_std"] is None
                else f"{float(row['OA_drop_std']):.6f}"
            )
            handle.write(
                f"{row['variant']},{row['label']},{row['disabled_factor']},{row['runs']},"
                f"{row['OA_mean']:.6f},{row['OA_std']:.6f},"
                f"{row['AA_mean']:.6f},{row['AA_std']:.6f},"
                f"{row['Kappa_mean']:.6f},{row['Kappa_std']:.6f},"
                f"{row['focus4_mean']:.6f},{row['focus4_std']:.6f},"
                f"{row['urban7_mean']:.6f},{row['urban7_std']:.6f},"
                f"{drop_csv},{drop_std_csv}\n"
            )

    with open(os.path.join(output_dir, "ablation_comparison.txt"), "w", encoding="utf-8") as handle:
        handle.write("Houston 2013 global-gated adaptive CDR-GWNet ablation (3 matched seeds)\n")
        handle.write("All dispersions are sample standard deviations (ddof=1).\n\n")
        for row in rows:
            drop = row["OA_drop_vs_full"]
            drop_std = row["OA_drop_std"]
            drop_text = (
                "n/a"
                if drop is None
                else f"{float(drop):+.4f} ± {float(drop_std):.4f}"
            )
            handle.write(
                f"{row['variant']:<10s} | "
                f"OA={row['OA_mean']:.4f} ± {row['OA_std']:.4f} | "
                f"AA={row['AA_mean']:.4f} ± {row['AA_std']:.4f} | "
                f"Kappa={row['Kappa_mean']:.4f} ± {row['Kappa_std']:.4f} | "
                f"OA drop={drop_text}\n"
            )

    with open(os.path.join(output_dir, "ablation_per_class.csv"), "w", encoding="utf-8") as handle:
        handle.write("variant,class_id,class_name,mean,sample_std\n")
        for name, results in all_results.items():
            values = np.stack([item["per_class"] for item in results], axis=0)
            for class_id, class_name in enumerate(CLASS_NAMES):
                handle.write(
                    f"{name},{class_id + 1},{class_name},"
                    f"{values[:, class_id].mean():.6f},"
                    f"{values[:, class_id].std(ddof=ddof):.6f}\n"
                )

    with open(os.path.join(output_dir, "ablation_run_metrics.csv"), "w", encoding="utf-8") as handle:
        handle.write("variant,run_id,seed,OA,AA,Kappa,focus4,urban7\n")
        for name, results in all_results.items():
            for run_id, item in enumerate(results, start=1):
                handle.write(
                    f"{name},{run_id},{item['seed']},"
                    f"{item['oa']:.8f},{item['aa']:.8f},{item['kappa']:.8f},"
                    f"{item['focus4']:.8f},{item['urban7']:.8f}\n"
                )

    with open(os.path.join(output_dir, "learned_global_gates.csv"), "w", encoding="utf-8") as handle:
        handle.write(
            "variant,run_id,seed,component,global_gate,effective_strength\n"
        )
        for name, results in all_results.items():
            for run_id, item in enumerate(results, start=1):
                for component in ("cdr", "wavelet", "strip", "urban"):
                    handle.write(
                        f"{name},{run_id},{item['seed']},{component},"
                        f"{item['component_gates'][component]:.8f},"
                        f"{item['component_strengths'][component]:.8f}\n"
                    )

    x = np.arange(len(rows), dtype=np.float64)
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for offset, metric, color in [
        (-width, "OA", "#2E86AB"),
        (0.0, "AA", "#F18F01"),
        (width, "Kappa", "#3B8C6E"),
    ]:
        means = [float(row[f"{metric}_mean"]) for row in rows]
        stds = [float(row[f"{metric}_std"]) for row in rows]
        ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=metric,
            color=color,
            alpha=0.88,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(row["variant"]) for row in rows], rotation=15)
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Houston 2013 CDR-GWNet Ablation (Mean ± Sample Std)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "ablation_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return rows



def maybe_run_diagnostic_cv(
    args,
    data: Dict[str, np.ndarray],
    device: torch.device,
    base_seed: int,
) -> None:
    """Optional internal diagnostic only.

    This is deliberately OFF by default.  The official Houston 2013 protocol is
    to train on TRLabel and evaluate on TSLabel.  Spatial CV is useful for
    detecting leakage or overfitting, but it is not the benchmark score.  In
    particular, strict patch-overlap-free CV is much harder than the official
    test set and should not be forced to reach the same OA.
    """
    hsi = data["hsi"]
    lidar = data["lidar"]
    tr_label = data["tr"]
    gt = data["gt"]
    ts_label = data["ts"]
    num_classes = int(max(gt.max(), tr_label.max(), ts_label.max()))

    print("\n" + "=" * 80)
    print("[OPTIONAL DIAGNOSTIC] spatial CV on TRLabel only; not used for final model selection")
    cv_results: List[EvalResult] = []
    cv_best_epochs: List[int] = []

    for fold in range(args.cv_folds):
        fold_seed = base_seed + 100 * fold
        print("\n" + "-" * 80)
        print(f"[CV FOLD {fold + 1}/{args.cv_folds}] seed={fold_seed}")
        train_mask, val_mask = classwise_spatial_train_val_split(
            tr_label,
            val_ratio=args.cv_val_ratio,
            block_size=args.block_size,
            seed=fold_seed,
            min_train_per_class=16,
            min_val_per_class=8,
        )
        _tr_coords, tr_labels = mask_to_coords_labels(train_mask)
        _va_coords, va_labels = mask_to_coords_labels(val_mask)
        print(f"[INFO] diagnostic split sizes -> train={len(tr_labels)} | val={len(va_labels)}")

        artifacts = fit_split(
            args=args,
            hsi=hsi,
            lidar=lidar,
            train_mask=train_mask,
            val_mask=val_mask,
            num_classes=num_classes,
            device=device,
            seed=fold_seed,
            epochs=args.cv_epochs,
            save_snapshots=False,
        )
        cv_best_epochs.append(artifacts.best_epoch)
        cv_results.append(artifacts.best_val)
        print(
            f"[CV BEST] epoch={artifacts.best_epoch} | "
            f"OA={artifacts.best_val.oa:.4f} | "
            f"AA={artifacts.best_val.aa:.4f} | "
            f"Kappa={artifacts.best_val.kappa:.4f}"
        )

    cv_oa = np.array([m.oa for m in cv_results], dtype=np.float64)
    cv_aa = np.array([m.aa for m in cv_results], dtype=np.float64)
    cv_k = np.array([m.kappa for m in cv_results], dtype=np.float64)
    print("\n" + "-" * 80)
    print(f"[DIAGNOSTIC CV SUMMARY] best_epochs={cv_best_epochs}")
    cv_ddof = 1 if len(cv_oa) > 1 else 0
    print(f"[DIAGNOSTIC CV SUMMARY] OA={cv_oa.mean():.4f} ± {cv_oa.std(ddof=cv_ddof):.4f}")
    print(f"[DIAGNOSTIC CV SUMMARY] AA={cv_aa.mean():.4f} ± {cv_aa.std(ddof=cv_ddof):.4f}")
    print(f"[DIAGNOSTIC CV SUMMARY] Kappa={cv_k.mean():.4f} ± {cv_k.std(ddof=cv_ddof):.4f}")



def _parse_metric_supports(value, fallback):
    if value is None:
        return [float(v) for v in fallback]
    if isinstance(value, (tuple, list)):
        vals = [float(v) for v in value]
    else:
        vals = [float(t.strip()) for t in str(value).split(',') if t.strip()]
    if not vals or any(v <= 0.0 for v in vals):
        raise ValueError('--wavelet-supports-m must contain positive comma-separated metric supports.')
    return vals


def _odd_kernel(k: int) -> int:
    k = int(k)
    if k < 3:
        raise ValueError('--strip-k must be >= 3.')
    return k if k % 2 == 1 else k + 1


class PhysicalScaleWaveletOp(nn.Module):
    """Metric heat-kernel graph wavelets on the patch lattice.

    For a target object support d_j (meters), ground sampling distance g
    (meters/pixel), and a diffusion kernel exp(-tau_j L), the diffusion length
    is set to sqrt(8 tau_j) = d_j / g. Hence tau_j = (d_j/g)^2 / 8.
    Supports larger than the patch field of view are rejected rather than
    silently converted into invalid graph scales.
    """
    def __init__(self, patch_size: int, supports_m: Sequence[float], gsd_m: float):
        super().__init__()
        if int(patch_size) < 3 or int(patch_size) % 2 == 0:
            raise ValueError('patch_size must be an odd integer >= 3.')
        if gsd_m <= 0.0:
            raise ValueError('--gsd-m must be positive.')
        supports_m = np.asarray([float(v) for v in supports_m], dtype=np.float32)
        if supports_m.size == 0 or np.any(supports_m <= 0.0):
            raise ValueError('--wavelet-supports-m must contain positive supports.')
        fov_m = float((patch_size - 1) * gsd_m)
        if float(supports_m.max()) > fov_m + 1e-6:
            raise ValueError(
                f'Largest wavelet support ({float(supports_m.max()):.3f} m) exceeds '
                f'the {fov_m:.3f} m patch field of view. Increase --patch-size or reduce supports.'
            )
        n = patch_size * patch_size
        coords = np.asarray([(i, j) for i in range(patch_size) for j in range(patch_size)], dtype=np.float32)
        adjacency = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                dy = abs(coords[i, 0] - coords[j, 0])
                dx = abs(coords[i, 1] - coords[j, 1])
                if max(dy, dx) == 1:
                    weight = math.exp(-(dx * dx + dy * dy) / 1.5)
                    adjacency[i, j] = weight
                    adjacency[j, i] = weight
        degree = np.diag(adjacency.sum(axis=1) + 1e-8)
        degree_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(degree)))
        laplacian = np.eye(n, dtype=np.float32) - degree_inv_sqrt @ adjacency @ degree_inv_sqrt
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        eigenvalues = np.clip(eigenvalues, 0.0, None)

        supports_px = supports_m / float(gsd_m)
        tau = (supports_px ** 2) / 8.0
        self.register_buffer('supports_m', torch.tensor(supports_m, dtype=torch.float32))
        self.register_buffer('supports_px', torch.tensor(supports_px, dtype=torch.float32))
        self.register_buffer('tau', torch.tensor(tau, dtype=torch.float32))
        low_tau = float((supports_px.min() ** 2) / 32.0)
        low = eigenvectors @ np.diag(np.exp(-low_tau * eigenvalues)) @ eigenvectors.T
        self.register_buffer('low_pass', torch.tensor(low, dtype=torch.float32))
        for idx, t in enumerate(tau.tolist()):
            band = t * eigenvalues * np.exp(-t * eigenvalues)
            self.register_buffer(f'wavelet_{idx}', torch.tensor(eigenvectors @ np.diag(band) @ eigenvectors.T, dtype=torch.float32))
        self.num_scales = int(len(tau))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs = [torch.einsum('nm,bmc->bnc', self.low_pass, x)]
        for i in range(self.num_scales):
            outs.append(torch.einsum('nm,bmc->bnc', getattr(self, f'wavelet_{i}'), x))
        return outs

class GraphWaveletFusion(nn.Module):
    """Local-first graph fusion with a learnable, explicitly bounded residual."""
    def __init__(self, in_ch: int, hidden_ch: int, patch_size: int,
                 supports_m: Sequence[float], gsd_m: float,
                 residual_init: float = 0.03, residual_max: float = 0.20,
                 enabled: bool = True):
        super().__init__()
        self.enabled = bool(enabled)
        self.proj = ConvBNAct(in_ch, hidden_ch, k=1, p=0)
        self.op = PhysicalScaleWaveletOp(patch_size, supports_m, gsd_m)
        self.linears = nn.ModuleList([nn.Linear(hidden_ch, hidden_ch) for _ in range(len(supports_m) + 1)])
        self.scale_gate = nn.Sequential(
            nn.Linear(hidden_ch, hidden_ch), nn.GELU(), nn.Linear(hidden_ch, len(supports_m) + 1)
        )
        self.center_idx = (patch_size * patch_size) // 2
        self.local_bypass = nn.Sequential(
            ConvBNAct(hidden_ch, hidden_ch, k=3, p=1, groups=hidden_ch),
            ConvBNAct(hidden_ch, hidden_ch, k=1, p=0, act=False),
        )
        self.wavelet_out = nn.Sequential(
            ConvBNAct(hidden_ch, hidden_ch, k=1, p=0),
            ConvBNAct(hidden_ch, hidden_ch, k=3, p=1, groups=hidden_ch),
            ConvBNAct(hidden_ch, hidden_ch, k=1, p=0, act=False),
        )
        gate_hidden = max(hidden_ch // 4, 8)
        self.residual_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_ch, gate_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(gate_hidden, hidden_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.residual_max = float(residual_max)
        self.residual_logit = nn.Parameter(torch.tensor(
            bounded_logit(residual_init, residual_max), dtype=torch.float32
        ))
        self.norm = nn.BatchNorm2d(hidden_ch)
        self.act = nn.GELU()

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.residual_logit.new_zeros(())
        return self.residual_max * torch.sigmoid(self.residual_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        b, c, h, w = x.shape
        local = self.local_bypass(x)
        base = x + local
        if not self.enabled:
            return self.act(self.norm(base))
        nodes = x.flatten(2).transpose(1, 2).contiguous()
        waves = self.op(nodes)
        center = nodes[:, self.center_idx, :]
        attn = torch.softmax(self.scale_gate(center), dim=-1)
        acc = 0.0
        for i, (wave, linear) in enumerate(zip(waves, self.linears)):
            acc = acc + attn[:, i].view(b, 1, 1) * linear(wave)
        wavelet = self.wavelet_out(acc.transpose(1, 2).reshape(b, c, h, w))
        y = base + self.residual_strength() * self.residual_gate(x) * wavelet
        return self.act(self.norm(y))


class FixedStripMixer(nn.Module):
    """Legacy horizontal/vertical strip baseline retained for directional ablation."""
    def __init__(self, in_ch: int, out_ch: int, strip_k: int = 5, drop_path: float = 0.0):
        super().__init__()
        k = _odd_kernel(strip_k)
        self.pre = ConvBNAct(in_ch, out_ch, k=1, p=0)
        self.h_local = ConvBNAct(out_ch, out_ch, k=(1, k), p=(0, k // 2), groups=out_ch)
        self.v_local = ConvBNAct(out_ch, out_ch, k=(k, 1), p=(k // 2, 0), groups=out_ch)
        self.mix = ConvBNAct(out_ch, out_ch, k=1, p=0, act=False)
        self.center_gate = nn.Sequential(nn.Linear(out_ch, out_ch), nn.GELU(), nn.Linear(out_ch, out_ch), nn.Sigmoid())
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        b, c, h, w = x.shape
        gate = self.center_gate(x[:, :, h // 2, w // 2]).view(b, c, 1, 1)
        h_local = self.h_local(x)
        v_local = self.v_local(x)
        h_strip = x.mean(dim=2, keepdim=True).expand(-1, -1, h, w)
        v_strip = x.mean(dim=3, keepdim=True).expand(-1, -1, h, w)
        y = self.mix((h_local + v_local + 0.5 * h_strip + 0.5 * v_strip) * gate)
        return self.act(self.norm(x + self.drop_path(y)))


class OrientationAdaptiveStripMixer(nn.Module):
    """Orientation-conditioned multi-length strip context.

    The module keeps distinct horizontal and vertical paths at two specified
    lengths (k and 2k-1). A spatial orientation gate is derived from the local
    feature-gradient field and selects the relevant path per location. It is
    therefore not equivalent to an unweighted sum of horizontal/vertical strips.
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        strip_k: int = 5,
        drop_path: float = 0.0,
        residual_init: float = 0.03,
        residual_max: float = 0.20,
        enabled: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        k = _odd_kernel(strip_k)
        k_long = _odd_kernel(2 * k - 1)
        self.k = int(k)
        self.k_long = int(k_long)
        self.pre = ConvBNAct(in_ch, out_ch, k=1, p=0)
        self.h_short = ConvBNAct(out_ch, out_ch, k=(1, k), p=(0, k // 2), groups=out_ch)
        self.v_short = ConvBNAct(out_ch, out_ch, k=(k, 1), p=(k // 2, 0), groups=out_ch)
        self.h_long = ConvBNAct(out_ch, out_ch, k=(1, k_long), p=(0, k_long // 2), groups=out_ch)
        self.v_long = ConvBNAct(out_ch, out_ch, k=(k_long, 1), p=(k_long // 2, 0), groups=out_ch)
        self.orientation_gate = nn.Sequential(
            nn.Conv2d(3, max(8, out_ch // 4), kernel_size=1), nn.GELU(),
            nn.Conv2d(max(8, out_ch // 4), 4, kernel_size=1),
        )
        self.center_gate = nn.Sequential(nn.Linear(out_ch, out_ch), nn.GELU(), nn.Linear(out_ch, out_ch), nn.Sigmoid())
        self.mix = ConvBNAct(out_ch, out_ch, k=1, p=0, act=False)
        self.local_bypass = nn.Sequential(
            ConvBNAct(out_ch, out_ch, k=3, p=1, groups=out_ch),
            ConvBNAct(out_ch, out_ch, k=1, p=0, act=False),
        )
        self.residual_max = float(residual_max)
        self.residual_logit = nn.Parameter(torch.tensor(
            bounded_logit(residual_init, residual_max), dtype=torch.float32
        ))
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path)

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.residual_logit.new_zeros(())
        return self.residual_max * torch.sigmoid(self.residual_logit)

    @staticmethod
    def _gradients(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gx = F.pad(z[..., 1:] - z[..., :-1], (0, 1, 0, 0))
        gy = F.pad(z[..., 1:, :] - z[..., :-1, :], (0, 0, 0, 1))
        return gx, gy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        b, c, h, w = x.shape
        base = x + self.local_bypass(x)
        if not self.enabled:
            return self.act(self.norm(base))
        scalar = x.mean(dim=1, keepdim=True)
        gx, gy = self._gradients(scalar)
        orient_in = torch.cat([scalar, gx.abs(), gy.abs()], dim=1)
        weights = torch.softmax(self.orientation_gate(orient_in), dim=1)
        contexts = torch.stack([self.h_short(x), self.v_short(x), self.h_long(x), self.v_long(x)], dim=1)
        context = (weights.unsqueeze(2) * contexts).sum(dim=1)
        center_gate = self.center_gate(x[:, :, h // 2, w // 2]).view(b, c, 1, 1)
        oriented = self.mix(context * center_gate)
        return self.act(self.norm(base + self.residual_strength() * self.drop_path(oriented)))


class IsotropicContextMixer(nn.Module):
    """Capacity-controlled strip ablation: no directional strip prior."""
    def __init__(self, in_ch: int, out_ch: int, drop_path: float = 0.0):
        super().__init__()
        self.pre = ConvBNAct(in_ch, out_ch, k=1, p=0)
        self.local = nn.Sequential(
            ConvBNAct(out_ch, out_ch, k=3, p=1, groups=out_ch),
            ConvBNAct(out_ch, out_ch, k=1, p=0, act=False),
        )
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        return self.act(self.norm(x + self.drop_path(self.local(x))))


class CrossModalDiscrepancyFusion(nn.Module):
    """Base concatenation plus a bounded discrepancy-aware correction.

    The base path receives the original stem features.  The correction path
    receives detached inputs so its discrepancy objective cannot distort the
    two upstream modality stems.
    """
    def __init__(
        self,
        hsi_ch: int,
        lidar_ch: int,
        out_ch: int,
        residual_init: float = 0.03,
        residual_max: float = 0.25,
        enabled: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.base_proj = ConvBNAct(hsi_ch + lidar_ch, out_ch, k=1, p=0)
        self.h_proj = ConvBNAct(hsi_ch, out_ch, k=1, p=0)
        self.l_proj = ConvBNAct(lidar_ch, out_ch, k=1, p=0)
        stat_hidden = max(8, out_ch // 2)
        self.stat_embed = nn.Sequential(
            nn.Linear(2 * out_ch, stat_hidden), nn.GELU(), nn.Linear(stat_hidden, out_ch), nn.Tanh()
        )
        gate_hidden = max(8, out_ch // 2)
        self.reliability = nn.Sequential(
            nn.Conv2d(4 * out_ch, gate_hidden, kernel_size=1), nn.GELU(),
            nn.Conv2d(gate_hidden, out_ch, kernel_size=1), nn.Sigmoid(),
        )
        self.delta_residual = nn.Sequential(
            ConvBNAct(out_ch, out_ch, k=1, p=0),
            ConvBNAct(out_ch, out_ch, k=3, p=1, groups=out_ch),
            ConvBNAct(out_ch, out_ch, k=1, p=0, act=False),
        )
        self.residual_max = float(residual_max)
        self.residual_logit = nn.Parameter(torch.tensor(
            bounded_logit(residual_init, residual_max), dtype=torch.float32
        ))

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.residual_logit.new_zeros(())
        return self.residual_max * torch.sigmoid(self.residual_logit)

    def forward(self, hsi: torch.Tensor, lidar: torch.Tensor):
        base = self.base_proj(torch.cat([hsi, lidar], dim=1))
        if not self.enabled:
            batch, channels, height, width = base.shape
            center = base[:, :, height // 2, width // 2]
            zeros = base.new_zeros((batch, 2 * channels))
            aux = {
                'h_center': center,
                'l_center': center,
                'stats': zeros,
                'agreement': base.new_ones((batch,)),
                'heterogeneity_index': base.new_zeros((batch,)),
                'reliability_mean': base.new_full((batch,), 0.5),
            }
            return base, aux
        h = self.h_proj(hsi.detach())
        l = self.l_proj(lidar.detach())
        h_mu = h.mean(dim=(2, 3))
        l_mu = l.mean(dim=(2, 3))
        h_std = torch.sqrt(h.var(dim=(2, 3), unbiased=False) + 1e-6)
        l_std = torch.sqrt(l.var(dim=(2, 3), unbiased=False) + 1e-6)
        h_norm = (h - h_mu[:, :, None, None]) / h_std[:, :, None, None]
        l_norm = (l - l_mu[:, :, None, None]) / l_std[:, :, None, None]
        local_delta = (h_norm - l_norm).abs()
        stats = torch.cat([h_mu - l_mu, torch.log(h_std) - torch.log(l_std)], dim=1)
        ctx = self.stat_embed(stats).view(h.shape[0], h.shape[1], 1, 1).expand_as(h)
        gate = self.reliability(torch.cat([h, l, local_delta, ctx], dim=1))
        mixed = gate * h + (1.0 - gate) * l
        correction = mixed - base + 0.05 * self.delta_residual(local_delta)
        fused = base + self.residual_strength() * correction
        h_idx, w_idx = h.shape[2] // 2, h.shape[3] // 2
        local_gap = local_delta.mean(dim=(1, 2, 3))
        global_gap = stats.abs().mean(dim=1)
        aux = {
            'h_center': h[:, :, h_idx, w_idx],
            'l_center': l[:, :, h_idx, w_idx],
            'stats': stats,
            'agreement': torch.exp(-local_gap.detach()),
            'heterogeneity_index': local_gap + global_gap,
            'reliability_mean': gate.mean(dim=(1, 2, 3)),
        }
        return fused, aux

class NaiveConcatFusion(nn.Module):
    """No-heterogeneity ablation: early concat plus 1x1 projection."""
    def __init__(self, hsi_ch: int, lidar_ch: int, out_ch: int):
        super().__init__()
        self.proj = ConvBNAct(hsi_ch + lidar_ch, out_ch, k=1, p=0)

    def forward(self, hsi: torch.Tensor, lidar: torch.Tensor):
        z = self.proj(torch.cat([hsi, lidar], dim=1))
        b, c, h, w = z.shape
        center = z[:, :, h // 2, w // 2]
        zeros = z.new_zeros((b, 2 * c))
        aux = {'h_center': center, 'l_center': center, 'stats': zeros, 'heterogeneity_index': z.new_zeros((b,))}
        return z, aux


def cross_modal_discrepancy_regularizer(aux: Dict[str, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    """Agreement-weighted sample and class-prototype consistency."""
    h = F.normalize(aux['h_center'], dim=1)
    l = F.normalize(aux['l_center'], dim=1)
    agreement = aux.get('agreement', torch.ones(h.shape[0], device=h.device, dtype=h.dtype)).detach()
    agreement = agreement / agreement.sum().clamp_min(1e-6)
    sample_gap = (h - l).pow(2).mean(dim=1)
    sample_term = (agreement * sample_gap).sum()
    proto_terms = []
    for cls in labels.unique():
        mask = labels == cls
        if int(mask.sum()) >= 2:
            proto_terms.append((h[mask].mean(dim=0) - l[mask].mean(dim=0)).pow(2).mean())
    proto_term = torch.stack(proto_terms).mean() if proto_terms else h.new_zeros(())
    return 0.60 * sample_term + 0.40 * proto_term

# Capture ablation helpers before overriding them, if this is an ablation file.
_PREV_NORMALIZE_ABLATION = globals().get('normalize_ablation_name')
_PREV_APPLY_ABLATION = globals().get('apply_ablation_variant')
_PREV_ABLATION_LABEL = globals().get('ablation_label')


def normalize_ablation_name(name: str) -> str:
    key = str(name).strip().lower().replace('-', '_')
    aliases = {
        'no_hetero': 'no_hetero', 'no_heterogeneity': 'no_hetero', 'no_discrepancy': 'no_hetero',
        'strip_hv': 'strip_hv', 'fixed_strip': 'strip_hv', 'legacy_strip': 'strip_hv',
    }
    if key in aliases:
        return aliases[key]
    if _PREV_NORMALIZE_ABLATION is not None:
        return _PREV_NORMALIZE_ABLATION(key)
    return key


def apply_ablation_variant(args, variant: str):
    normalized = normalize_ablation_name(variant)
    if normalized in {'no_hetero', 'strip_hv'}:
        out = copy.deepcopy(args)
        out.ablation = normalized
        if normalized == 'no_hetero':
            out.hetero_loss_w = 0.0
        return out
    if _PREV_APPLY_ABLATION is not None:
        return _PREV_APPLY_ABLATION(args, normalized)
    out = copy.deepcopy(args)
    out.ablation = normalized
    return out


def ablation_label(variant: str) -> str:
    normalized = normalize_ablation_name(variant)
    labels = {
        'no_hetero': 'w/o discrepancy-aware fusion/regularizer',
        'strip_hv': 'fixed H/V strip baseline',
    }
    if normalized in labels:
        return labels[normalized]
    if _PREV_ABLATION_LABEL is not None:
        return _PREV_ABLATION_LABEL(normalized)
    return normalized


class DatasetGlobalResidual(nn.Module):
    """One dataset-level gate plus a stable, one-sided RMS residual controller.

    The gate is a single hard-sigmoid scalar, so it can reach exactly zero.
    Residual RMS is capped at the base RMS but is never scaled upward.  The
    unbounded ablation changes only amplitude parameterization (sigmoid to
    softplus); tensor widths and parameter counts remain unchanged.
    """
    def __init__(
        self,
        residual_init: float,
        residual_max: float,
        *,
        enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__()
        if residual_init <= 0.0:
            raise ValueError("residual_init must be positive.")
        if residual_max <= residual_init:
            raise ValueError("residual_max must exceed residual_init.")
        self.enabled = bool(enabled)
        self.bounded = bool(bounded)
        self.residual_max = float(residual_max)
        initial_logit = (
            bounded_logit(residual_init, residual_max)
            if self.bounded
            else math.log(math.expm1(float(residual_init)))
        )
        self.residual_logit = nn.Parameter(
            torch.tensor(initial_logit, dtype=torch.float32)
        )
        # hardsigmoid(0) = 0.5; unlike a sample-conditioned MLP this adds only
        # one scalar degree of freedom per branch.
        self.gate_logit = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.progress = 1.0

    def set_progress(self, value: float) -> None:
        self.progress = float(min(1.0, max(0.0, value)))

    def amplitude(self) -> torch.Tensor:
        if self.bounded:
            return self.residual_max * torch.sigmoid(self.residual_logit)
        return F.softplus(self.residual_logit)

    def gate_activity(self) -> torch.Tensor:
        if not self.enabled:
            return self.gate_logit.new_zeros(())
        return F.hardsigmoid(self.gate_logit)

    def effective_strength(self) -> torch.Tensor:
        return self.amplitude() * self.gate_activity()

    def forward(self, base: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.progress <= 0.0:
            return base
        residual_rms = residual.float().pow(2).mean(
            (1, 2, 3), keepdim=True
        ).add(1e-6).sqrt()
        base_rms = base.float().pow(2).mean(
            (1, 2, 3), keepdim=True
        ).add(1e-6).sqrt().detach()
        rms_gain = torch.clamp(
            base_rms / residual_rms.clamp_min(1e-6), max=1.0
        ).to(residual.dtype)
        controlled = residual * rms_gain
        scale = self.effective_strength().to(residual.dtype) * float(self.progress)
        return base + scale * controlled


class GlobalGatedGraphWaveletFusion(GraphWaveletFusion):
    """Physical-scale graph wavelet with one dataset-level residual gate."""
    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        patch_size: int,
        supports_m: Sequence[float],
        gsd_m: float,
        residual_init: float = 0.03,
        residual_max: float = 0.20,
        enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__(
            in_ch, hidden_ch, patch_size, supports_m, gsd_m,
            residual_init=residual_init, residual_max=residual_max,
            enabled=True,
        )
        del self.residual_gate
        del self.residual_logit
        self.residual = DatasetGlobalResidual(
            residual_init, residual_max, enabled=enabled, bounded=bounded
        )
        self.enabled = bool(enabled)

    def residual_strength(self) -> torch.Tensor:
        return self.residual.effective_strength()

    def gate_activity(self) -> torch.Tensor:
        return self.residual.gate_activity()

    def set_progress(self, value: float) -> None:
        self.residual.set_progress(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        b, c, h, w = x.shape
        local = self.local_bypass(x)
        base = x + local
        if not self.enabled:
            return self.act(self.norm(base))
        nodes = x.flatten(2).transpose(1, 2).contiguous()
        waves = self.op(nodes)
        center = nodes[:, self.center_idx, :]
        attn = torch.softmax(self.scale_gate(center), dim=-1)
        acc = 0.0
        for i, (wave, linear) in enumerate(zip(waves, self.linears)):
            acc = acc + attn[:, i].view(b, 1, 1) * linear(wave)
        wavelet = self.wavelet_out(acc.transpose(1, 2).reshape(b, c, h, w))
        return self.act(self.norm(self.residual(base, wavelet)))


class GlobalGatedOrientationStripMixer(OrientationAdaptiveStripMixer):
    """Orientation strip branch with one dataset-level residual gate."""
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        strip_k: int = 5,
        drop_path: float = 0.0,
        residual_init: float = 0.03,
        residual_max: float = 0.20,
        enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__(
            in_ch, out_ch, strip_k=strip_k, drop_path=drop_path,
            residual_init=residual_init, residual_max=residual_max,
            enabled=True,
        )
        del self.residual_logit
        self.residual = DatasetGlobalResidual(
            residual_init, residual_max, enabled=enabled, bounded=bounded
        )
        self.enabled = bool(enabled)

    def residual_strength(self) -> torch.Tensor:
        return self.residual.effective_strength()

    def gate_activity(self) -> torch.Tensor:
        return self.residual.gate_activity()

    def set_progress(self, value: float) -> None:
        self.residual.set_progress(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        b, c, h, w = x.shape
        base = x + self.local_bypass(x)
        if not self.enabled:
            return self.act(self.norm(base))
        scalar = x.mean(dim=1, keepdim=True)
        gx, gy = self._gradients(scalar)
        orient_in = torch.cat([scalar, gx.abs(), gy.abs()], dim=1)
        weights = torch.softmax(self.orientation_gate(orient_in), dim=1)
        contexts = torch.stack(
            [self.h_short(x), self.v_short(x), self.h_long(x), self.v_long(x)],
            dim=1,
        )
        context = (weights.unsqueeze(2) * contexts).sum(dim=1)
        center_gate = self.center_gate(
            x[:, :, h // 2, w // 2]
        ).view(b, c, 1, 1)
        oriented = self.mix(context * center_gate)
        return self.act(self.norm(self.residual(base, self.drop_path(oriented))))


class GlobalGatedCDRFusion(CrossModalDiscrepancyFusion):
    """CDR retains its internal modality reliability and adds one global gate."""
    def __init__(
        self,
        hsi_ch: int,
        lidar_ch: int,
        out_ch: int,
        residual_init: float = 0.03,
        residual_max: float = 0.25,
        enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__(
            hsi_ch, lidar_ch, out_ch,
            residual_init=residual_init, residual_max=residual_max,
            enabled=True,
        )
        del self.residual_logit
        self.residual = DatasetGlobalResidual(
            residual_init, residual_max, enabled=enabled, bounded=bounded
        )
        self.enabled = bool(enabled)

    def residual_strength(self) -> torch.Tensor:
        return self.residual.effective_strength()

    def gate_activity(self) -> torch.Tensor:
        return self.residual.gate_activity()

    def set_progress(self, value: float) -> None:
        self.residual.set_progress(value)

    def forward(self, hsi: torch.Tensor, lidar: torch.Tensor):
        base = self.base_proj(torch.cat([hsi, lidar], dim=1))
        if not self.enabled:
            batch, channels, height, width = base.shape
            center = base[:, :, height // 2, width // 2]
            zeros = base.new_zeros((batch, 2 * channels))
            aux = {
                "h_center": center,
                "l_center": center,
                "stats": zeros,
                "agreement": base.new_ones((batch,)),
                "heterogeneity_index": base.new_zeros((batch,)),
                "reliability_mean": base.new_full((batch,), 0.5),
                "cdr_gate_mean": base.new_zeros((batch,)),
            }
            return base, aux
        h = self.h_proj(hsi.detach())
        l = self.l_proj(lidar.detach())
        h_mu = h.mean(dim=(2, 3))
        l_mu = l.mean(dim=(2, 3))
        h_std = torch.sqrt(h.var(dim=(2, 3), unbiased=False) + 1e-6)
        l_std = torch.sqrt(l.var(dim=(2, 3), unbiased=False) + 1e-6)
        h_norm = (h - h_mu[:, :, None, None]) / h_std[:, :, None, None]
        l_norm = (l - l_mu[:, :, None, None]) / l_std[:, :, None, None]
        local_delta = (h_norm - l_norm).abs()
        stats = torch.cat(
            [h_mu - l_mu, torch.log(h_std) - torch.log(l_std)], dim=1
        )
        ctx = self.stat_embed(stats).view(
            h.shape[0], h.shape[1], 1, 1
        ).expand_as(h)
        reliability = self.reliability(
            torch.cat([h, l, local_delta, ctx], dim=1)
        )
        mixed = reliability * h + (1.0 - reliability) * l
        correction = mixed - base + 0.05 * self.delta_residual(local_delta)
        fused = self.residual(base, correction)
        cy, cx = h.shape[2] // 2, h.shape[3] // 2
        local_gap = local_delta.mean(dim=(1, 2, 3))
        global_gap = stats.abs().mean(dim=1)
        aux = {
            "h_center": h[:, :, cy, cx],
            "l_center": l[:, :, cy, cx],
            "stats": stats,
            "agreement": torch.exp(-local_gap.detach()),
            "heterogeneity_index": local_gap + global_gap,
            "reliability_mean": reliability.mean(dim=(1, 2, 3)),
            "cdr_gate_mean": self.gate_activity().expand(h.shape[0]),
        }
        return fused, aux


class _RevisedCDRGWNet(nn.Module):
    def __init__(self, hsi_channels, pca_channels, num_classes, patch_size, base_ch,
                 lidar_ch, graph_ch, urban_ch, dropout, drop_path,
                 gsd_m, wavelet_supports_m, strip_k, hetero_loss_w,
                 cdr_residual_init=0.03, cdr_residual_max=0.25,
                 wavelet_residual_init=0.03, wavelet_residual_max=0.20,
                 strip_residual_init=0.03, strip_residual_max=0.20,
                 urban_mix_init=0.03, urban_mix_max=0.20,
                 gate_penalty_w=5e-5, regularizer_warmup=30,
                 branch_warmup_epochs=10, branch_ramp_epochs=20,
                 cdr_enabled=True, wavelet_enabled=True,
                 strip_enabled=True, urban_enabled=True,
                 residual_bounded=True,
                 ablation='full'):
        super().__init__()
        self.ablation = str(ablation)
        self.cdr_enabled = bool(cdr_enabled)
        self.wavelet_enabled = bool(wavelet_enabled)
        self.strip_enabled = bool(strip_enabled)
        self.urban_enabled = bool(urban_enabled)
        self.residual_bounded = bool(residual_bounded)
        if self.ablation == 'no_center' and 'PlainHSIStem' in globals():
            self.hsi_stem = PlainHSIStem(hsi_channels, pca_channels, base_ch)
        else:
            self.hsi_stem = HSIStem(hsi_channels, pca_channels, base_ch, drop_path=drop_path)
        if self.ablation == 'with_relief':
            self.lidar_stem = LiDARReliefStem(lidar_ch)
        elif self.ablation == 'no_lidar' and 'ZeroLiDARStem' in globals():
            self.lidar_stem = ZeroLiDARStem(lidar_ch)
        else:
            self.lidar_stem = PlainLiDARStem(lidar_ch)

        hsi_ch = base_ch * 2
        fused_ch = hsi_ch + lidar_ch
        self.hetero = GlobalGatedCDRFusion(
            hsi_ch, lidar_ch, fused_ch,
            residual_init=cdr_residual_init,
            residual_max=cdr_residual_max,
            enabled=self.cdr_enabled,
            bounded=self.residual_bounded,
        )
        self.graph = GlobalGatedGraphWaveletFusion(
            fused_ch, graph_ch, patch_size, wavelet_supports_m, gsd_m,
            residual_init=wavelet_residual_init,
            residual_max=wavelet_residual_max,
            enabled=self.wavelet_enabled,
            bounded=self.residual_bounded,
        )

        strip_in_ch = fused_ch + graph_ch
        self.urban_strip = GlobalGatedOrientationStripMixer(
            strip_in_ch, urban_ch, strip_k=strip_k, drop_path=drop_path,
            residual_init=strip_residual_init,
            residual_max=strip_residual_max,
            enabled=self.strip_enabled,
            bounded=self.residual_bounded,
        )

        self.center_mlp = nn.Sequential(nn.Linear(fused_ch, base_ch), nn.GELU(), nn.LayerNorm(base_ch))
        fusion_dim = base_ch + base_ch + lidar_ch + graph_ch + urban_ch + base_ch
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, num_classes),
        )
        urban_vec_dim = urban_ch + graph_ch + base_ch
        self.urban_head = nn.Sequential(
            nn.Linear(urban_vec_dim, 128), nn.GELU(), nn.Dropout(dropout * 0.6), nn.Linear(128, len(URBAN_IDS)),
        )
        self.urban_mix_max = float(urban_mix_max)
        self.urban_mix_logit = nn.Parameter(torch.tensor(
            bounded_logit(urban_mix_init, urban_mix_max), dtype=torch.float32
        ))
        self.urban_gate_logit = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.branch_warmup_epochs = max(0, int(branch_warmup_epochs))
        self.branch_ramp_epochs = max(1, int(branch_ramp_epochs))
        self._residual_progress = 1.0
        self.hetero_loss_w = float(hetero_loss_w)
        self.gate_penalty_w = float(gate_penalty_w)
        self.regularizer_warmup = max(1, int(regularizer_warmup))
        self.register_buffer('urban_class_ids', torch.tensor(URBAN_IDS, dtype=torch.long))
        self.register_buffer('metric_supports_m', torch.tensor([float(v) for v in wavelet_supports_m], dtype=torch.float32))
        self.gsd_m = float(gsd_m)
        self.strip_k = int(_odd_kernel(strip_k))

    def urban_mix_strength(self) -> torch.Tensor:
        if not self.urban_enabled:
            return self.urban_mix_logit.new_zeros(())
        amplitude = self.urban_mix_max * torch.sigmoid(self.urban_mix_logit)
        return (
            amplitude
            * F.hardsigmoid(self.urban_gate_logit)
            * float(self._residual_progress)
        )

    def urban_gate_activity(self) -> torch.Tensor:
        if not self.urban_enabled:
            return self.urban_gate_logit.new_zeros(())
        return F.hardsigmoid(self.urban_gate_logit)

    def set_training_epoch(self, epoch: int) -> None:
        if int(epoch) <= self.branch_warmup_epochs:
            progress = 0.0
        else:
            progress = min(
                1.0,
                float(int(epoch) - self.branch_warmup_epochs)
                / float(self.branch_ramp_epochs),
            )
        self._residual_progress = progress
        self.hetero.set_progress(progress)
        self.graph.set_progress(progress)
        self.urban_strip.set_progress(progress)

    def component_gates(self) -> Dict[str, torch.Tensor]:
        return {
            "cdr": self.hetero.gate_activity(),
            "wavelet": self.graph.gate_activity(),
            "strip": self.urban_strip.gate_activity(),
            "urban": self.urban_gate_activity(),
        }

    def component_strengths(self) -> Dict[str, torch.Tensor]:
        zero = self.urban_mix_logit.new_zeros(())
        return {
            'cdr': self.hetero.residual_strength() if hasattr(self.hetero, 'residual_strength') else zero,
            'wavelet': self.graph.residual_strength() if hasattr(self.graph, 'residual_strength') else zero,
            'strip': self.urban_strip.residual_strength() if hasattr(self.urban_strip, 'residual_strength') else zero,
            'urban': self.urban_mix_strength(),
        }

    def gate_penalty(self) -> torch.Tensor:
        return torch.stack(list(self.component_gates().values())).sum()

    def fuse_urban_conditionals(
        self,
        logits: torch.Tensor,
        urban_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Refine probabilities inside the urban group without changing its mass."""
        log_probs = F.log_softmax(logits, dim=1)
        urban_main = logits.index_select(1, self.urban_class_ids)
        base_cond = F.softmax(urban_main, dim=1)
        aux_cond = F.softmax(urban_logits, dim=1)
        mix = self.urban_mix_strength()
        refined_cond = ((1.0 - mix) * base_cond + mix * aux_cond).clamp_min(1e-8)
        urban_log_mass = torch.logsumexp(
            log_probs.index_select(1, self.urban_class_ids), dim=1, keepdim=True
        )
        fused = log_probs.clone()
        fused[:, self.urban_class_ids] = urban_log_mass + refined_cond.log()
        return fused

    def forward(self, raw_hsi, pca_hsi, lidar, return_aux: bool = False):
        raw_feat, scan_feat = self.hsi_stem(raw_hsi, pca_hsi)
        lidar_feat = self.lidar_stem(lidar)
        hsi_feat = torch.cat([raw_feat, scan_feat], dim=1)
        graph_in, hetero_aux = self.hetero(hsi_feat, lidar_feat)
        graph_feat = self.graph(graph_in)
        strip_feat = self.urban_strip(torch.cat([graph_in, graph_feat], dim=1))
        b, _, h, w = graph_in.shape
        center_feat = self.center_mlp(graph_in[:, :, h // 2, w // 2])
        pooled = torch.cat([
            raw_feat.mean(dim=(2,3)), scan_feat.mean(dim=(2,3)), lidar_feat.mean(dim=(2,3)),
            graph_feat.mean(dim=(2,3)), strip_feat.mean(dim=(2,3)), center_feat,
        ], dim=1)
        logits = self.head(pooled)
        urban_vec = torch.cat([
            strip_feat[:, :, h // 2, w // 2].detach(),
            graph_feat[:, :, h // 2, w // 2].detach(),
            center_feat.detach(),
        ], dim=1)
        urban_logits = self.urban_head(urban_vec)
        fused_logits = (
            self.fuse_urban_conditionals(logits, urban_logits)
            if self.urban_enabled
            else F.log_softmax(logits, dim=1)
        )
        if return_aux:
            return fused_logits, urban_logits, hetero_aux
        return fused_logits


# Dataset-specific aliases preserve the original builder API.
class SlimWaveletHoustonNet(_RevisedCDRGWNet):
    pass

class SlimWaveletTrentonNet(_RevisedCDRGWNet):
    pass

# Paper-facing alias for the selected main architecture.
class MainNoCenterCDRGWNet(SlimWaveletHoustonNet):
    pass


def make_builder(args, hsi_channels: int, pca_channels: int, num_classes: int):
    default_gsd = 2.5 if 'Houston' in globals().get('__name__', '') or 'houston' in str(getattr(args, 'output_dir', '')).lower() else 1.0
    # Both main programs receive gsd_m from their own parser; this fallback only
    # protects direct programmatic calls.
    gsd_m = float(getattr(args, 'gsd_m', default_gsd))
    supports = _parse_metric_supports(getattr(args, 'wavelet_supports_m', None), [5.0, 10.0, 20.0, 40.0])
    cls = SlimWaveletHoustonNet if 'load_houston_2013' in globals() else SlimWaveletTrentonNet
    def _builder():
        return cls(
            hsi_channels=hsi_channels, pca_channels=pca_channels, num_classes=num_classes,
            patch_size=args.patch_size, base_ch=args.base_ch, lidar_ch=args.lidar_ch,
            graph_ch=args.graph_ch, urban_ch=args.urban_ch, dropout=args.dropout,
            drop_path=args.drop_path,
            gsd_m=gsd_m, wavelet_supports_m=supports, strip_k=int(getattr(args, 'strip_k', 5)),
            hetero_loss_w=float(getattr(args, 'hetero_loss_w', 0.003)),
            cdr_residual_init=float(getattr(args, 'cdr_residual_init', 0.03)),
            cdr_residual_max=float(getattr(args, 'cdr_residual_max', 0.25)),
            wavelet_residual_init=float(getattr(args, 'wavelet_residual_init', 0.03)),
            wavelet_residual_max=float(getattr(args, 'wavelet_residual_max', 0.20)),
            strip_residual_init=float(getattr(args, 'strip_residual_init', 0.03)),
            strip_residual_max=float(getattr(args, 'strip_residual_max', 0.20)),
            urban_mix_init=float(getattr(args, 'urban_mix_init', 0.03)),
            urban_mix_max=float(getattr(args, 'urban_mix_max', 0.20)),
            gate_penalty_w=float(getattr(args, 'gate_penalty_w', 5e-5)),
            regularizer_warmup=int(getattr(args, 'regularizer_warmup', 30)),
            branch_warmup_epochs=int(getattr(args, 'branch_warmup_epochs', 10)),
            branch_ramp_epochs=int(getattr(args, 'branch_ramp_epochs', 20)),
            cdr_enabled=bool(getattr(args, 'cdr_enabled', True)),
            wavelet_enabled=bool(getattr(args, 'wavelet_enabled', True)),
            strip_enabled=bool(getattr(args, 'strip_enabled', True)),
            urban_enabled=bool(getattr(args, 'urban_enabled', True)),
            residual_bounded=bool(getattr(args, 'residual_bounded', True)),
            ablation=getattr(args, 'ablation', 'full'),
        )
    return _builder


# =============================================================================
# Performance Revision: shared scene cache, tensor-native augmentation, CUDA AMP,
# and platform-aware data loading.  These definitions intentionally supersede
# the corresponding baseline helpers above while preserving the benchmark
# protocol: TRLabel only for preprocessing/training and TSLabel only for final
# evaluation and map export.
# =============================================================================



@dataclass
class ScenePadCache:
    """One reflected-pad cache shared by every dataset view of one prepared scene.

    The tensors are channel-first views over the NumPy pads.  No additional
    channel-first scene copy is materialized; DataLoader collation creates the
    contiguous batch tensor only for the selected patches.
    """
    patch_size: int
    radius: int
    hsi_pad: np.ndarray
    pca_pad: np.ndarray
    lidar_pad: np.ndarray
    hsi_chw: torch.Tensor
    pca_chw: torch.Tensor
    lidar_chw: torch.Tensor

    @property
    def padded_nbytes(self) -> int:
        return int(self.hsi_pad.nbytes + self.pca_pad.nbytes + self.lidar_pad.nbytes)


@dataclass
class PreparedScene:
    """Train-mask-fitted transforms and their single shared patch cache."""
    hsi_norm: np.ndarray
    pca_hsi: np.ndarray
    lidar_norm: np.ndarray
    pca_model: PCA
    cache: ScenePadCache


def build_scene_pad_cache(
    hsi: np.ndarray,
    pca_hsi: np.ndarray,
    lidar: np.ndarray,
    patch_size: int,
) -> ScenePadCache:
    """Build a reflected-padding cache once per fitted scene, not per dataset."""
    patch_size = int(patch_size)
    if patch_size < 3 or patch_size % 2 == 0:
        raise ValueError("--patch-size must be an odd integer >= 3.")
    radius = patch_size // 2

    def _pad(x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        return np.pad(x, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")

    hsi_pad = _pad(hsi)
    pca_pad = _pad(pca_hsi)
    lidar_pad = _pad(lidar)
    return ScenePadCache(
        patch_size=patch_size,
        radius=radius,
        hsi_pad=hsi_pad,
        pca_pad=pca_pad,
        lidar_pad=lidar_pad,
        hsi_chw=torch.from_numpy(hsi_pad).permute(2, 0, 1),
        pca_chw=torch.from_numpy(pca_pad).permute(2, 0, 1),
        lidar_chw=torch.from_numpy(lidar_pad).permute(2, 0, 1),
    )


def prepare_scene(
    hsi: np.ndarray,
    lidar: np.ndarray,
    train_mask: np.ndarray,
    pca_dim: int,
    patch_size: int,
) -> PreparedScene:
    """Fit all transforms on train_mask only and construct exactly one pad cache."""
    hsi_norm, _, _ = fit_standardize_train_only(hsi, train_mask)
    lidar_norm, _, _ = fit_standardize_train_only(lidar, train_mask)
    pca_hsi, pca_model = fit_pca_train_only(hsi_norm, train_mask, pca_dim)
    cache = build_scene_pad_cache(hsi_norm, pca_hsi, lidar_norm, patch_size)
    return PreparedScene(hsi_norm, pca_hsi, lidar_norm, pca_model, cache)


class HoustonPatchDataset(Dataset):
    """Patch view over a shared cache.

    Geometric/noise augmentation is deliberately *not* performed here.  It is
    applied once per collated batch on the training device, which eliminates the
    previous per-sample NumPy rotation/flip/copy bottleneck.
    """
    def __init__(
        self,
        hsi: np.ndarray,
        pca_hsi: np.ndarray,
        lidar: np.ndarray,
        coords: np.ndarray,
        labels: np.ndarray,
        patch_size: int,
        augment: bool = False,
        cache: Optional[ScenePadCache] = None,
    ) -> None:
        super().__init__()
        self.coords = np.ascontiguousarray(coords, dtype=np.int64)
        self.labels = np.ascontiguousarray(labels, dtype=np.int64)
        self.patch_size = int(patch_size)
        self.radius = self.patch_size // 2
        self.augment = bool(augment)  # retained for API compatibility; deferred to batch transform.
        self.cache = cache if cache is not None else build_scene_pad_cache(hsi, pca_hsi, lidar, self.patch_size)
        if self.cache.patch_size != self.patch_size:
            raise ValueError("Dataset patch_size and ScenePadCache patch_size disagree.")

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        y, x = self.coords[idx]
        ps = self.patch_size
        # y/x refer to unpadded coordinates; cache views include the reflected offset.
        hsi_patch = self.cache.hsi_chw[:, y:y + ps, x:x + ps]
        pca_patch = self.cache.pca_chw[:, y:y + ps, x:x + ps]
        lidar_patch = self.cache.lidar_chw[:, y:y + ps, x:x + ps]
        return hsi_patch, pca_patch, lidar_patch, int(self.labels[idx]), torch.tensor((y, x), dtype=torch.long)


def _resolve_num_workers(requested: int) -> int:
    """Choose a conservative default that does not duplicate the scene on spawn platforms."""
    requested = int(requested)
    if requested >= 0:
        return requested
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return 0
    cpu_count = os.cpu_count() or 2
    return max(0, min(4, cpu_count // 2))


def _loader_kwargs(
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int,
) -> Dict[str, object]:
    kwargs: Dict[str, object] = {
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(persistent_workers)
        kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    return kwargs


def get_loaders(
    hsi_norm: np.ndarray,
    pca_hsi: np.ndarray,
    lidar_norm: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    patch_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    *,
    cache: Optional[ScenePadCache] = None,
    persistent_workers: bool = False,
    prefetch_factor: int = 2,
) -> Tuple[DataLoader, Optional[DataLoader], np.ndarray, np.ndarray]:
    train_coords, train_labels = mask_to_coords_labels(train_mask)
    val_coords, val_labels = mask_to_coords_labels(val_mask)
    if cache is None:
        cache = build_scene_pad_cache(hsi_norm, pca_hsi, lidar_norm, patch_size)

    train_ds = HoustonPatchDataset(
        hsi_norm, pca_hsi, lidar_norm, train_coords, train_labels,
        patch_size, augment=False, cache=cache,
    )
    loader_kwargs = _loader_kwargs(num_workers, pin_memory, persistent_workers, prefetch_factor)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )

    if len(val_labels) > 0:
        val_ds = HoustonPatchDataset(
            hsi_norm, pca_hsi, lidar_norm, val_coords, val_labels,
            patch_size, augment=False, cache=cache,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )
    else:
        val_loader = None
    return train_loader, val_loader, train_labels, val_labels


def _copy_to_device(x: torch.Tensor, device: torch.device, non_blocking: bool) -> torch.Tensor:
    return x.to(device, non_blocking=non_blocking)


def _apply_batch_geometry(
    x: torch.Tensor,
    rotations: torch.Tensor,
    flip_h: torch.Tensor,
    flip_v: torch.Tensor,
) -> torch.Tensor:
    """Apply per-sample D4 geometry through four batched groups, not Python/NumPy per patch."""
    out = torch.empty_like(x)
    for k in range(4):
        ids = torch.nonzero(rotations == k, as_tuple=False).flatten()
        if ids.numel() == 0:
            continue
        y = torch.rot90(x.index_select(0, ids), k=k, dims=(-2, -1)) if k else x.index_select(0, ids)
        h_mask = flip_h.index_select(0, ids).view(-1, 1, 1, 1)
        v_mask = flip_v.index_select(0, ids).view(-1, 1, 1, 1)
        y = torch.where(h_mask, torch.flip(y, dims=(-1,)), y)
        y = torch.where(v_mask, torch.flip(y, dims=(-2,)), y)
        out.index_copy_(0, ids, y)
    return out


def batch_patch_augment(
    raw_hsi: torch.Tensor,
    pca_hsi: torch.Tensor,
    lidar: torch.Tensor,
    hsi_noise_std: float = 0.008,
    lidar_noise_std: float = 0.008,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tensor-native equivalent of the original label-preserving augmentation policy."""
    batch = raw_hsi.shape[0]
    if batch == 0:
        return raw_hsi, pca_hsi, lidar
    device = raw_hsi.device
    rotations = torch.randint(0, 4, (batch,), device=device)
    flip_h = torch.rand(batch, device=device) < 0.5
    flip_v = torch.rand(batch, device=device) < 0.5
    raw_hsi = _apply_batch_geometry(raw_hsi, rotations, flip_h, flip_v)
    pca_hsi = _apply_batch_geometry(pca_hsi, rotations, flip_h, flip_v)
    lidar = _apply_batch_geometry(lidar, rotations, flip_h, flip_v)

    hsi_noise_mask = (torch.rand(batch, 1, 1, 1, device=device) < 0.50).to(raw_hsi.dtype)
    lidar_noise_mask = (torch.rand(batch, 1, 1, 1, device=device) < 0.25).to(lidar.dtype)
    raw_hsi = raw_hsi + hsi_noise_mask * torch.randn_like(raw_hsi) * float(hsi_noise_std)
    lidar = lidar + lidar_noise_mask * torch.randn_like(lidar) * float(lidar_noise_std)
    return raw_hsi, pca_hsi, lidar


def _autocast_context(device: torch.device, use_amp: bool, amp_dtype: torch.dtype):
    if device.type == "cuda" and use_amp:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    ema,
    class_weights,
    urban_class_weights,
    label_smoothing,
    urban_aux_w,
    focus_boost,
    *,
    epoch: int = 1,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    scaler=None,
    non_blocking: bool = False,
) -> float:
    if hasattr(model, "set_training_epoch"):
        model.set_training_epoch(epoch)
    if ema is not None and hasattr(ema.shadow, "set_training_epoch"):
        ema.shadow.set_training_epoch(epoch)
    model.train()
    running = torch.zeros((), dtype=torch.float32, device=device)
    total = 0
    for raw_hsi, pca_hsi, lidar, labels, _coords in loader:
        raw_hsi = _copy_to_device(raw_hsi, device, non_blocking)
        pca_hsi = _copy_to_device(pca_hsi, device, non_blocking)
        lidar = _copy_to_device(lidar, device, non_blocking)
        labels = _copy_to_device(labels, device, non_blocking)
        raw_hsi, pca_hsi, lidar = batch_patch_augment(raw_hsi, pca_hsi, lidar)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, use_amp, amp_dtype):
            logits, urban_logits, hetero_aux = model(raw_hsi, pca_hsi, lidar, return_aux=True)
            effective_urban_aux_w = urban_aux_w
            if hasattr(model, "urban_gate_activity"):
                effective_urban_aux_w = (
                    urban_aux_w
                    * float(getattr(model, "_residual_progress", 1.0))
                    * model.urban_gate_activity().detach()
                )
            loss = compute_train_loss(
                logits, urban_logits, labels, class_weights, urban_class_weights,
                label_smoothing=label_smoothing,
                urban_aux_w=effective_urban_aux_w,
                focus_boost=focus_boost,
            )
            warmup = max(1, int(getattr(model, "regularizer_warmup", 1)))
            hetero_w = float(getattr(model, "hetero_loss_w", 0.0)) * min(1.0, float(epoch) / warmup)
            if hetero_w > 0.0:
                cdr_gate = (
                    model.hetero.gate_activity()
                    if hasattr(model.hetero, "gate_activity")
                    else logits.new_ones(())
                )
                loss = loss + hetero_w * cdr_gate * cross_modal_discrepancy_regularizer(
                    hetero_aux, labels
                )
            gate_penalty_w = float(getattr(model, "gate_penalty_w", 0.0))
            if gate_penalty_w > 0.0 and hasattr(model, "gate_penalty"):
                loss = loss + (
                    gate_penalty_w
                    * float(getattr(model, "_residual_progress", 1.0))
                    * model.gate_penalty()
                )

        scaler_enabled = scaler is not None and scaler.is_enabled()
        if scaler_enabled:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        if ema is not None:
            ema.update(model)

        batch_size = labels.size(0)
        running.add_(loss.detach().float() * batch_size)
        total += int(batch_size)
    return float((running / max(total, 1)).item())


@torch.no_grad()
def infer_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta: bool = False,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    non_blocking = bool(device.type == "cuda" and getattr(loader, "pin_memory", False))

    for raw_hsi, pca_hsi, lidar, labels, _coords in loader:
        raw_hsi = _copy_to_device(raw_hsi, device, non_blocking)
        pca_hsi = _copy_to_device(pca_hsi, device, non_blocking)
        lidar = _copy_to_device(lidar, device, non_blocking)

        with _autocast_context(device, use_amp, amp_dtype):
            if not tta:
                logits = model(raw_hsi, pca_hsi, lidar)
            else:
                transforms = (
                    lambda a, b, c: (a, b, c),
                    lambda a, b, c: (torch.flip(a, dims=[-1]), torch.flip(b, dims=[-1]), torch.flip(c, dims=[-1])),
                    lambda a, b, c: (torch.flip(a, dims=[-2]), torch.flip(b, dims=[-2]), torch.flip(c, dims=[-2])),
                    lambda a, b, c: (torch.rot90(a, 1, dims=[-2, -1]), torch.rot90(b, 1, dims=[-2, -1]), torch.rot90(c, 1, dims=[-2, -1])),
                    lambda a, b, c: (torch.rot90(a, 2, dims=[-2, -1]), torch.rot90(b, 2, dims=[-2, -1]), torch.rot90(c, 2, dims=[-2, -1])),
                    lambda a, b, c: (torch.rot90(a, 3, dims=[-2, -1]), torch.rot90(b, 3, dims=[-2, -1]), torch.rot90(c, 3, dims=[-2, -1])),
                )
                logits_sum = None
                for transform in transforms:
                    a, b, c = transform(raw_hsi, pca_hsi, lidar)
                    view_logits = model(a, b, c)
                    logits_sum = view_logits if logits_sum is None else logits_sum + view_logits
                logits = logits_sum / float(len(transforms))

        logits_all.append(logits.float().cpu())
        labels_all.append(labels.cpu())
    return torch.cat(logits_all, dim=0).numpy(), torch.cat(labels_all, dim=0).numpy()


@torch.no_grad()
def infer_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta: bool = False,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[np.ndarray, np.ndarray]:
    logits, labels = infer_logits(model, loader, device, tta=tta, use_amp=use_amp, amp_dtype=amp_dtype)
    probs = torch.softmax(torch.from_numpy(logits).float(), dim=1).numpy()
    return probs, labels


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    tta: bool = False,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> EvalResult:
    logits, labels = infer_logits(model, loader, device, tta=tta, use_amp=use_amp, amp_dtype=amp_dtype)
    return compute_metrics(labels, logits.argmax(axis=1), num_classes)


@torch.no_grad()
def evaluate_ensemble(
    state_list: Sequence[Dict[str, torch.Tensor]],
    model_builder,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    tta: bool,
    ensemble_mode: str = "probs",
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> EvalResult:
    """Reuse one model instance; weights change but the architecture/operators do not."""
    if not state_list:
        raise ValueError("Ensemble state_list is empty.")
    model = model_builder().to(device)
    accum: Optional[np.ndarray] = None
    labels_ref: Optional[np.ndarray] = None
    try:
        for state in state_list:
            model.load_state_dict(state, strict=True)
            if ensemble_mode == "logits":
                values, labels = infer_logits(model, loader, device, tta=tta, use_amp=use_amp, amp_dtype=amp_dtype)
            elif ensemble_mode == "probs":
                values, labels = infer_probs(model, loader, device, tta=tta, use_amp=use_amp, amp_dtype=amp_dtype)
            else:
                raise ValueError(f"Unknown ensemble_mode={ensemble_mode}; use 'probs' or 'logits'.")
            if accum is None:
                accum = values.astype(np.float64, copy=True)
                labels_ref = labels
            else:
                accum += values.astype(np.float64, copy=False)
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    mean_values = accum / float(len(state_list))
    return compute_metrics(labels_ref, mean_values.argmax(axis=1), num_classes)


def ensemble_predict(
    state_list: Sequence[Dict[str, torch.Tensor]],
    model_builder,
    loader: DataLoader,
    device: torch.device,
    tta: bool,
    ensemble_mode: str = "probs",
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prediction counterpart of evaluate_ensemble with one reusable model."""
    if not state_list:
        raise ValueError("Ensemble state_list is empty.")
    model = model_builder().to(device)
    accum: Optional[np.ndarray] = None
    labels_ref: Optional[np.ndarray] = None
    try:
        for state in state_list:
            model.load_state_dict(state, strict=True)
            if ensemble_mode == "logits":
                values, labels = infer_logits(model, loader, device, tta=tta, use_amp=use_amp, amp_dtype=amp_dtype)
            elif ensemble_mode == "probs":
                values, labels = infer_probs(model, loader, device, tta=tta, use_amp=use_amp, amp_dtype=amp_dtype)
            else:
                raise ValueError(f"Unknown ensemble_mode={ensemble_mode}; use 'probs' or 'logits'.")
            if accum is None:
                accum = values.astype(np.float64, copy=True)
                labels_ref = labels
            else:
                accum += values.astype(np.float64, copy=False)
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return (accum / float(len(state_list))).argmax(axis=1).astype(np.int64), labels_ref.astype(np.int64)


def fit_split(
    args,
    hsi: np.ndarray,
    lidar: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    num_classes: int,
    device: torch.device,
    seed: int,
    epochs: int,
    save_snapshots: bool,
    *,
    prepared: Optional[PreparedScene] = None,
) -> TrainArtifacts:
    """Train one split, reusing precomputed transforms/cache when supplied."""
    set_seed(seed)
    if prepared is None:
        prepared = prepare_scene(hsi, lidar, train_mask, args.pca_dim, args.patch_size)

    non_blocking = bool(device.type == "cuda" and args.pin_memory)
    train_loader, val_loader, train_labels, _ = get_loaders(
        prepared.hsi_norm,
        prepared.pca_hsi,
        prepared.lidar_norm,
        train_mask,
        val_mask,
        args.patch_size,
        args.batch_size,
        args.resolved_num_workers,
        args.pin_memory,
        cache=prepared.cache,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )

    builder = make_builder(args, prepared.hsi_norm.shape[-1], prepared.pca_hsi.shape[-1], num_classes)
    model = builder().to(device)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    class_weights = compute_class_weights(train_labels, num_classes=num_classes).to(device)
    urban_class_weights = compute_subset_class_weights(train_labels, URBAN_IDS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=args.lr * 0.05)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = _make_grad_scaler(enabled=bool(use_amp and amp_dtype == torch.float16))

    snapshot_epochs = set()
    if save_snapshots:
        default_fracs = [0.60, 0.70, 0.80, 0.88, 0.94, 1.00]
        fracs = parse_fraction_list(getattr(args, "snapshot_fracs", ""), default_fracs)
        snapshot_epochs = {max(1, min(epochs, int(round(f * epochs)))) for f in fracs}

    best_score = -1.0
    best_epoch = -1
    best_val = EvalResult(0.0, 0.0, 0.0, np.zeros(num_classes), np.zeros((num_classes, num_classes), dtype=np.int64), np.array([]), np.array([]))
    snapshot_states: List[Dict[str, torch.Tensor]] = []

    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(
            model, train_loader, optimizer, device, ema,
            class_weights=class_weights,
            urban_class_weights=urban_class_weights,
            label_smoothing=args.label_smoothing,
            urban_aux_w=args.urban_aux_w,
            focus_boost=args.focus_boost,
            epoch=epoch,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
            non_blocking=non_blocking,
        )
        scheduler.step()

        if val_loader is not None:
            eval_model = ema.shadow if ema is not None else model
            val_res = evaluate(eval_model, val_loader, device, num_classes, tta=False, use_amp=use_amp, amp_dtype=amp_dtype)
            focus4 = class_group_mean(val_res.per_class_acc, FOCUS_IDS)
            urban7 = class_group_mean(val_res.per_class_acc, URBAN_IDS)
            score = val_res.oa + 0.55 * val_res.kappa + 0.22 * val_res.aa + 0.24 * focus4 + 0.10 * urban7
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_val = val_res
        else:
            best_epoch = epochs
            best_score = 0.0

        if save_snapshots and epoch in snapshot_epochs:
            source = ema.shadow if ema is not None else model
            snapshot_states.append({key: value.detach().cpu().clone() for key, value in source.state_dict().items()})

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            lr_now = optimizer.param_groups[0]["lr"]
            if val_loader is not None:
                report_val = best_val if epoch == best_epoch else val_res
                print(
                    f"epoch {epoch:03d}/{epochs} | loss={loss:.4f} | "
                    f"val_OA={report_val.oa:.4f} | val_AA={report_val.aa:.4f} | "
                    f"val_Kappa={report_val.kappa:.4f} | "
                    f"val_focus4={class_group_mean(report_val.per_class_acc, FOCUS_IDS):.4f} | lr={lr_now:.2e}"
                )
            else:
                print(f"epoch {epoch:03d}/{epochs} | loss={loss:.4f} | lr={lr_now:.2e}")

    if save_snapshots and not snapshot_states:
        source = ema.shadow if ema is not None else model
        snapshot_states.append({key: value.detach().cpu().clone() for key, value in source.state_dict().items()})

    # Release references before the next seed starts; snapshots remain CPU tensors.
    del train_loader, val_loader, model, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return TrainArtifacts(best_epoch=best_epoch, best_score=best_score, best_val=best_val, snapshot_states=snapshot_states)


def write_experiment_manifest(args, data: Dict[str, np.ndarray], output_dir: str) -> None:
    """Record provenance plus performance controls without recording test labels."""
    script_path = os.path.abspath(__file__)
    with open(script_path, "rb") as handle:
        script_sha256 = hashlib.sha256(handle.read()).hexdigest()
    params = {
        key: value for key, value in vars(args).items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }
    manifest = {
        "method": "Global-gated adaptive CDR-GWNet ablation",
        "revision": "dataset-level hard gates + one-sided RMS control + matched three-seed factor ablation",
        "script": os.path.basename(script_path),
        "script_sha256": script_sha256,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "arguments": params,
        "hsi_shape": list(np.asarray(data["hsi"]).shape),
        "lidar_shape": list(np.asarray(data["lidar"]).shape),
        "train_label_count": int((np.asarray(data["tr"]) > 0).sum()),
        "test_label_count": int((np.asarray(data["ts"]) > 0).sum()),
        "protocol": "TRLabel only for preprocessing, training, and diagnostic validation; TSLabel only for final evaluation and map export.",
        "performance_contract": (
            "One factor disabled at a time while the base/local path, tensor widths, "
            "total parameter allocation, optimizer, epochs, and matched seeds remain fixed. "
            "One EMA checkpoint per run; no ensemble or TTA."
        ),
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "experiment_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def inspect_learned_controls(
    state: Dict[str, torch.Tensor],
    model_builder,
    final_epoch: int,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Read dataset-level gates and effective strengths from one EMA state."""
    model = model_builder()
    model.load_state_dict(state, strict=True)
    if hasattr(model, "set_training_epoch"):
        model.set_training_epoch(final_epoch)
    gates = {
        key: float(value.detach().cpu())
        for key, value in model.component_gates().items()
    }
    strengths = {
        key: float(value.detach().cpu())
        for key, value in model.component_strengths().items()
    }
    del model
    return gates, strengths


def run_single_protocol(
    args,
    data: Dict[str, np.ndarray],
    device: torch.device,
    run_id: int,
    base_seed: int,
    prepared: Optional[PreparedScene] = None,
) -> Dict:
    """Official leakage-controlled run with one fitted scene/cache reused throughout."""
    hsi, lidar = data["hsi"], data["lidar"]
    tr_label, ts_label, gt = data["tr"], data["ts"], data["gt"]
    num_classes = int(max(gt.max(), tr_label.max(), ts_label.max()))
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_amp = bool(args.amp and device.type == "cuda")

    print("\n" + "#" * 88)
    print(
        f"[ABLATION {args.ablation_variant}] "
        f"[RUN {run_id}/{args.runs}] seed={base_seed}"
    )
    if args.diagnostic_cv:
        maybe_run_diagnostic_cv(args, data, device, base_seed)

    print("\n" + "=" * 80)
    print("[STAGE B] Official full training on TRLabel only")
    print(f"[INFO] fixed final epochs={args.final_epochs}; one EMA model; final checkpoint only")
    print("[INFO] no TSLabel access during training/preprocessing/model selection")

    full_train_mask = tr_label.copy()
    empty_val = np.zeros_like(tr_label, dtype=np.int64)
    if prepared is None:
        prepared = prepare_scene(hsi, lidar, full_train_mask, args.pca_dim, args.patch_size)
    cache_mb = prepared.cache.padded_nbytes / (1024.0 ** 2)
    print(f"[INFO] full-train PCA dims={prepared.pca_model.n_components_}; shared padded cache={cache_mb:.1f} MiB")

    test_coords, test_labels = mask_to_coords_labels(ts_label)
    test_ds = HoustonPatchDataset(
        prepared.hsi_norm, prepared.pca_hsi, prepared.lidar_norm,
        test_coords, test_labels, args.patch_size, augment=False, cache=prepared.cache,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        **_loader_kwargs(args.resolved_num_workers, args.pin_memory, args.persistent_workers, args.prefetch_factor),
    )
    model_builder = make_builder(args, prepared.hsi_norm.shape[-1], prepared.pca_hsi.shape[-1], num_classes)
    final_seed = base_seed
    print("\n" + "-" * 80)
    print(f"[SINGLE EMA MODEL] seed={final_seed} | epochs={args.final_epochs}")
    artifacts = fit_split(
        args=args,
        hsi=hsi,
        lidar=lidar,
        train_mask=full_train_mask,
        val_mask=empty_val,
        num_classes=num_classes,
        device=device,
        seed=final_seed,
        epochs=args.final_epochs,
        save_snapshots=True,
        prepared=prepared,
    )
    if len(artifacts.snapshot_states) != 1:
        raise RuntimeError(
            f"Single-model protocol expected one final EMA state, got {len(artifacts.snapshot_states)}."
        )
    state_list = artifacts.snapshot_states
    learned_gates, learned_strengths = inspect_learned_controls(
        state_list[0], model_builder, args.final_epochs
    )
    print(f"[LEARNED GLOBAL GATES] {learned_gates}")
    print(f"[EFFECTIVE BRANCH STRENGTHS] {learned_strengths}")

    print("\n" + "=" * 80)
    print("[STAGE C] Official TSLabel inference with the single EMA model")
    test_res = evaluate_ensemble(
        state_list, model_builder, test_loader, device, num_classes,
        tta=args.tta, ensemble_mode=args.ensemble_mode,
        use_amp=use_amp, amp_dtype=amp_dtype,
    )
    print(f"[RUN {run_id} TEST] OA={test_res.oa:.4f} | AA={test_res.aa:.4f} | Kappa={test_res.kappa:.4f}")
    print(f"[RUN {run_id} TEST] focus4={class_group_mean(test_res.per_class_acc, FOCUS_IDS):.4f} | urban7={class_group_mean(test_res.per_class_acc, URBAN_IDS):.4f}")
    print("[TEST] Per-class accuracy")
    for cls_idx in range(num_classes):
        print(f"  {cls_idx + 1:02d}. {CLASS_NAMES[cls_idx]:<18s} : {test_res.per_class_acc[cls_idx]:.4f}")

    test_pred = test_res.y_pred.astype(np.int64)
    run_dir = os.path.join(args.output_dir, f"run_{run_id:02d}")
    paths: Dict[str, str] = {}
    if args.save_artifacts:
        print("\n" + "=" * 80)
        print(f"[STAGE D] Saving run {run_id} official artifacts")
        os.makedirs(run_dir, exist_ok=True)
        checkpoint_path = os.path.join(run_dir, "final_ema_state.pt")
        torch.save(state_list[0], checkpoint_path)
        paths["checkpoint"] = checkpoint_path
        paths.update(save_run_test_artifacts(
            run_dir=run_dir,
            gt=gt,
            ts_label=ts_label,
            test_coords=test_coords,
            test_pred=test_pred,
            eval_result=test_res,
            run_id=run_id,
            dpi=args.artifact_dpi,
        ))
        if args.predict_all_labeled:
            print("[INFO] Predicting all labeled pixels for paper-style all-label map...")
            full_coords, full_labels = mask_to_coords_labels(gt)
            full_ds = HoustonPatchDataset(
                prepared.hsi_norm, prepared.pca_hsi, prepared.lidar_norm,
                full_coords, full_labels, args.patch_size, augment=False, cache=prepared.cache,
            )
            full_loader = DataLoader(
                full_ds,
                batch_size=args.batch_size,
                shuffle=False,
                drop_last=False,
                **_loader_kwargs(args.resolved_num_workers, args.pin_memory, args.persistent_workers, args.prefetch_factor),
            )
            full_pred, _ = ensemble_predict(
                state_list, model_builder, full_loader, device,
                tta=args.tta, ensemble_mode=args.ensemble_mode,
                use_amp=use_amp, amp_dtype=amp_dtype,
            )
            paths.update(save_all_labeled_artifacts(
                run_dir=run_dir, gt=gt, full_coords=full_coords,
                full_pred=full_pred, run_id=run_id, dpi=args.artifact_dpi,
            ))
            print(f"[SAVED] All-labeled map artifacts -> {os.path.abspath(run_dir)}")
        else:
            print("[INFO] Skipped all-labeled map inference. Use --predict-all-labeled to enable it.")
    else:
        print("[INFO] Per-run maps/checkpoints disabled; use --save-artifacts to enable them.")

    return {
        "seed": int(base_seed),
        "oa": test_res.oa,
        "aa": test_res.aa,
        "kappa": test_res.kappa,
        "focus4": class_group_mean(test_res.per_class_acc, FOCUS_IDS),
        "urban7": class_group_mean(test_res.per_class_acc, URBAN_IDS),
        "per_class": test_res.per_class_acc.copy(),
        "run_dir": run_dir,
        "paths": paths,
        "selected_epoch": args.final_epochs,
        "component_gates": learned_gates,
        "component_strengths": learned_strengths,
        "y_pred": test_pred.copy(),
    }


def _run_self_test() -> None:
    """CPU forward/backward smoke test for all six matched configurations."""
    torch.set_num_threads(1)
    parameter_counts = {}
    for name in ABLATION_ORDER:
        config = ABLATION_CONFIGS[name]
        model = SlimWaveletHoustonNet(
            hsi_channels=144, pca_channels=40, num_classes=15,
            patch_size=15, base_ch=32, lidar_ch=24, graph_ch=36, urban_ch=28,
            dropout=0.16, drop_path=0.03,
            gsd_m=2.5, wavelet_supports_m=[5.0, 10.0, 20.0, 30.0], strip_k=5,
            hetero_loss_w=0.003 if config["cdr_enabled"] else 0.0,
            cdr_residual_init=0.03, cdr_residual_max=0.25,
            wavelet_residual_init=0.03, wavelet_residual_max=0.20,
            strip_residual_init=0.03, strip_residual_max=0.20,
            urban_mix_init=0.03, urban_mix_max=0.20,
            gate_penalty_w=5e-5, regularizer_warmup=30,
            branch_warmup_epochs=10, branch_ramp_epochs=20,
            cdr_enabled=config["cdr_enabled"],
            wavelet_enabled=config["wavelet_enabled"],
            strip_enabled=config["strip_enabled"],
            urban_enabled=config["urban_enabled"],
            residual_bounded=config["residual_bounded"],
            ablation="no_center",
        )
        raw = torch.randn(2, 144, 15, 15)
        pca = torch.randn(2, 40, 15, 15)
        lidar = torch.randn(2, 1, 15, 15)
        logits, urban_logits, aux = model(raw, pca, lidar, return_aux=True)
        loss = logits.square().mean()
        if config["urban_enabled"]:
            loss = loss + urban_logits.square().mean()
        if config["cdr_enabled"]:
            loss = loss + cross_modal_discrepancy_regularizer(aux, torch.tensor([0, 1]))
        loss.backward()
        parameter_counts[name] = sum(parameter.numel() for parameter in model.parameters())
        print(
            f"[SELF-TEST PASS] {name:<10s} logits={tuple(logits.shape)} "
            f"urban={tuple(urban_logits.shape)} params={parameter_counts[name]}"
        )
    if len(set(parameter_counts.values())) != 1:
        raise RuntimeError(f"Ablation parameter counts differ: {parameter_counts}")


def validate_ablation_models(
    base_args,
    variants: Sequence[str],
    prepared: PreparedScene,
) -> Dict[str, int]:
    """Exercise every active variant before starting the long training jobs."""
    parameter_counts: Dict[str, int] = {}
    raw_channels = int(prepared.hsi_norm.shape[-1])
    pca_channels = int(prepared.pca_hsi.shape[-1])
    patch = int(base_args.patch_size)
    for name in variants:
        variant_args = configure_factor_ablation(base_args, name)
        model = make_builder(
            variant_args,
            hsi_channels=raw_channels,
            pca_channels=pca_channels,
            num_classes=len(CLASS_NAMES),
        )().cpu().eval()
        config = ABLATION_CONFIGS[name]
        expected_flags = {
            "cdr_enabled": bool(config["cdr_enabled"]),
            "wavelet_enabled": bool(config["wavelet_enabled"]),
            "strip_enabled": bool(config["strip_enabled"]),
            "urban_enabled": bool(config["urban_enabled"]),
            "residual_bounded": bool(config["residual_bounded"]),
        }
        observed_flags = {
            key: bool(getattr(model, key)) for key in expected_flags
        }
        if observed_flags != expected_flags:
            raise RuntimeError(
                f"{name}: ablation flags were not propagated: "
                f"expected={expected_flags}, observed={observed_flags}"
            )
        parameter_counts[name] = sum(parameter.numel() for parameter in model.parameters())
        with torch.inference_mode():
            logits, urban_logits, aux = model(
                torch.zeros(1, raw_channels, patch, patch),
                torch.zeros(1, pca_channels, patch, patch),
                torch.zeros(1, 1, patch, patch),
                return_aux=True,
            )
        if tuple(logits.shape) != (1, len(CLASS_NAMES)):
            raise RuntimeError(f"{name}: invalid logits shape {tuple(logits.shape)}")
        if tuple(urban_logits.shape) != (1, len(URBAN_IDS)):
            raise RuntimeError(f"{name}: invalid urban logits shape {tuple(urban_logits.shape)}")
        if "heterogeneity_index" not in aux:
            raise RuntimeError(f"{name}: CDR auxiliary contract is incomplete.")
        del model, logits, urban_logits, aux
    if len(set(parameter_counts.values())) != 1:
        raise RuntimeError(
            "Capacity-control failure: ablation variants have different total parameter counts: "
            f"{parameter_counts}"
        )
    print(f"[CHECK PASS] all ablations construct/forward correctly; total parameters={next(iter(parameter_counts.values())):,}")
    return parameter_counts


def main() -> None:
    parser = argparse.ArgumentParser("Global-gated adaptive CDR-GWNet ablation for Houston 2013")
    parser.add_argument("--data-root", type=str, default="E:/PythonProject1/Houston/")
    parser.add_argument("--output-dir", type=str, default="houston2013_globalgate_cdr_gwnet_ablation_runs")
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(ABLATION_ORDER),
        help="Comma-separated subset of: full,no_cdr,no_wavelet,no_strip,no_urban,unbounded_residual",
    )
    parser.add_argument("--self-test", action="store_true", help="Run a synthetic forward/backward smoke test without .mat inputs.")
    parser.add_argument("--save-artifacts", dest="save_artifacts", action="store_true", default=False)
    parser.add_argument("--no-save-artifacts", dest="save_artifacts", action="store_false")
    parser.add_argument("--predict-all-labeled", dest="predict_all_labeled", action="store_true", default=False)
    parser.add_argument("--skip-all-labeled-map", dest="predict_all_labeled", action="store_false")
    parser.add_argument("--artifact-dpi", type=int, default=300)
    parser.add_argument("--runs", type=int, default=3, help="Independent repetitions; the paper protocol uses exactly 3.")
    parser.add_argument("--patch-size", type=int, default=15)
    parser.add_argument("--pca-dim", type=int, default=40)
    parser.add_argument("--final-epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=4e-4)
    parser.add_argument("--num-workers", type=int, default=-1, help="-1 = platform-aware auto (0 on Windows/macOS; <=4 workers on Linux).")
    parser.add_argument("--prefetch-factor", type=int, default=2)
    worker_group = parser.add_mutually_exclusive_group()
    worker_group.add_argument("--persistent-workers", dest="persistent_workers", action="store_true")
    worker_group.add_argument("--no-persistent-workers", dest="persistent_workers", action="store_false")
    parser.set_defaults(persistent_workers=None)
    pin_group = parser.add_mutually_exclusive_group()
    pin_group.add_argument("--pin-memory", dest="pin_memory", action="store_true")
    pin_group.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--lidar-ch", type=int, default=24)
    parser.add_argument("--graph-ch", type=int, default=36)
    parser.add_argument("--urban-ch", type=int, default=28)
    parser.add_argument("--dropout", type=float, default=0.16)
    parser.add_argument("--drop-path", type=float, default=0.03)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--focus-boost", type=float, default=0.0)
    parser.add_argument("--urban-aux-w", type=float, default=0.04)
    parser.add_argument("--gsd-m", type=float, default=2.5)
    parser.add_argument("--wavelet-supports-m", type=str, default="5,10,20,30")
    parser.add_argument("--strip-k", type=int, default=5)
    parser.add_argument("--hetero-loss-w", type=float, default=0.003)
    parser.add_argument("--regularizer-warmup", type=int, default=30)
    parser.add_argument("--branch-warmup-epochs", type=int, default=10)
    parser.add_argument("--branch-ramp-epochs", type=int, default=20)
    parser.add_argument("--cdr-residual-init", type=float, default=0.03)
    parser.add_argument("--cdr-residual-max", type=float, default=0.25)
    parser.add_argument("--wavelet-residual-init", type=float, default=0.03)
    parser.add_argument("--wavelet-residual-max", type=float, default=0.20)
    parser.add_argument("--strip-residual-init", type=float, default=0.03)
    parser.add_argument("--strip-residual-max", type=float, default=0.20)
    parser.add_argument("--urban-mix-init", type=float, default=0.03)
    parser.add_argument("--urban-mix-max", type=float, default=0.20)
    parser.add_argument("--gate-penalty-w", type=float, default=5e-5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", default=True)
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--allow-tf32", action="store_true", help="Optional CUDA throughput setting; changes float32 numerical paths, so validate parity before reporting.")
    args = parser.parse_args()

    variants = parse_ablation_variants(args.variants)
    args.ablation = "no_center"
    args.ablation_variant = "full"
    args.cdr_enabled = True
    args.wavelet_enabled = True
    args.strip_enabled = True
    args.urban_enabled = True
    args.residual_bounded = True
    args.tta = False
    args.ensemble_mode = "probs"
    args.snapshot_fracs = "1.00"
    args.diagnostic_cv = False

    if args.self_test:
        _run_self_test()
        return
    if args.final_epochs <= 0:
        raise ValueError("--final-epochs must be positive.")
    if args.runs != 3:
        raise ValueError("--runs must be 3 for the fixed three-run reporting protocol.")
    if args.branch_warmup_epochs < 0 or args.branch_ramp_epochs <= 0:
        raise ValueError("Branch warm-up must be non-negative and ramp must be positive.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable.")
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.cpu_threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)

    args.resolved_num_workers = _resolve_num_workers(args.num_workers)
    if args.pin_memory is None:
        args.pin_memory = device.type == "cuda"
    if args.persistent_workers is None:
        args.persistent_workers = bool(args.resolved_num_workers > 0 and not sys.platform.startswith("win") and sys.platform != "darwin")

    data = load_houston_2013(args.data_root)
    hsi, lidar, tr_label, ts_label = data["hsi"], data["lidar"], data["tr"], data["ts"]
    output_root = os.path.abspath(args.output_dir)
    os.makedirs(output_root, exist_ok=True)

    print(f"[INFO] data-root={args.data_root}")
    print(f"[INFO] output-dir={output_root}")
    print(f"[INFO] HSI shape={hsi.shape}, LiDAR shape={lidar.shape}")
    print(f"[INFO] total train labels={int((tr_label > 0).sum())}, total test labels={int((ts_label > 0).sum())}")
    print(f"[INFO] device={device}; AMP={bool(args.amp and device.type == 'cuda')} ({args.amp_dtype}); TF32={bool(args.allow_tf32 and device.type == 'cuda')}")
    print(f"[INFO] loader: workers={args.resolved_num_workers}, pin_memory={args.pin_memory}, persistent_workers={args.persistent_workers}, prefetch_factor={args.prefetch_factor}")
    print(f"[INFO] variants={variants}")
    print(f"[INFO] training jobs={len(variants)} variants × {args.runs} seeds = {len(variants) * args.runs}")
    print("[INFO] matched seeds, preprocessing, widths, optimizer, epochs, EMA, and inference policy.")
    print("[INFO] maps/checkpoints are disabled by default; pass --save-artifacts only if needed.")
    print("[INFO] protocol invariant: TRLabel only for preprocessing/training; TSLabel only for final evaluation/maps.")

    print("[INFO] fitting train-only preprocessing once and sharing it across all variants/runs...")
    prepared = prepare_scene(hsi, lidar, tr_label, args.pca_dim, args.patch_size)
    print(
        f"[INFO] PCA dims={prepared.pca_model.n_components_}; "
        f"shared padded cache={prepared.cache.padded_nbytes / (1024.0 ** 2):.1f} MiB"
    )
    validate_ablation_models(args, variants, prepared)

    all_results: Dict[str, List[Dict]] = {}
    for variant_index, variant in enumerate(variants, start=1):
        variant_args = configure_factor_ablation(args, variant)
        variant_args.output_dir = os.path.join(output_root, variant)
        os.makedirs(variant_args.output_dir, exist_ok=True)
        write_experiment_manifest(variant_args, data, variant_args.output_dir)
        config = ABLATION_CONFIGS[variant]
        print("\n" + "=" * 88)
        print(f"[VARIANT {variant_index}/{len(variants)}] {variant}: {config['label']}")
        print(f"[DISABLED] {config['disabled_factor']}")
        print(
            "[ACTIVE] "
            f"CDR={variant_args.cdr_enabled}, "
            f"wavelet={variant_args.wavelet_enabled}, "
            f"strip={variant_args.strip_enabled}, "
            f"urban={variant_args.urban_enabled}, "
            f"bounded={variant_args.residual_bounded}"
        )
        variant_results: List[Dict] = []
        for run_id in range(1, variant_args.runs + 1):
            base_seed = variant_args.seed + (run_id - 1)
            set_seed(base_seed)
            variant_results.append(
                run_single_protocol(
                    variant_args,
                    data,
                    device,
                    run_id,
                    base_seed,
                    prepared=prepared,
                )
            )
        all_results[variant] = variant_results
        summary = summarize_runs(
            variant_results,
            os.path.join(variant_args.output_dir, "summary"),
        )
        ddof = int(summary["ddof"])
        print(
            f"[{variant} SUMMARY] "
            f"OA={summary['oa'].mean():.4f} ± {summary['oa'].std(ddof=ddof):.4f} | "
            f"AA={summary['aa'].mean():.4f} ± {summary['aa'].std(ddof=ddof):.4f} | "
            f"Kappa={summary['kappa'].mean():.4f} ± {summary['kappa'].std(ddof=ddof):.4f}"
        )

    rows = save_ablation_comparison(all_results, os.path.join(output_root, "comparison"))
    print("\n" + "#" * 88)
    print("Final ablation comparison (mean ± sample std)")
    for row in rows:
        print(
            f"{row['variant']:<10s} | "
            f"OA={row['OA_mean']:.4f} ± {row['OA_std']:.4f} | "
            f"AA={row['AA_mean']:.4f} ± {row['AA_std']:.4f} | "
            f"Kappa={row['Kappa_mean']:.4f} ± {row['Kappa_std']:.4f}"
        )
    print(f"[SAVED] Comparison tables -> {os.path.join(output_root, 'comparison')}")


if __name__ == "__main__":
    main()
