# -*- coding: utf-8 -*-
"""
Matched-seed ablation study for global-gated adaptive CDR-GWNet on Houston 2018.

Six configurations test five claimed factors with identical data protocol,
preprocessing, widths, optimizer, epoch budget, EMA policy, and matched seeds:

1. full: complete no-center global-gated adaptive CDR-GWNet;
2. no_cdr: the cross-modal discrepancy residual and its regularizer are disabled;
3. no_wavelet: the metric graph-wavelet residual is disabled;
4. no_strip: the orientation-adaptive strip residual is disabled;
5. no_urban: the urban auxiliary loss and mass-preserving fusion are disabled;
6. unbounded_residual: CDR/wavelet/strip amplitudes retain their initial values
   and parameter counts, but use positive unbounded softplus parameterization.

The formal model uses one dataset-level hard gate per branch and a one-sided RMS
controller that can attenuate a residual but never amplify it. The urban
conditional mixture remains bounded so it stays a valid convex distribution.

Disabled branches retain their parameters, local bypasses, output dimensions,
and the same no-center HSI trunk. Every configuration trains one EMA model for
each of three matched seeds. Results are reported as mean ± sample standard
deviation (ddof=1). houston_test is used only for final evaluation.
"""

import argparse
import csv
import copy
import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import zipfile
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

DEFAULT_DATA_ROOT = r"E:\PythonProject1\Houston2018"
DEFAULT_OUTPUT_DIR = r"E:\PythonProject1\Houston2018\houston2018_globalgate_cdr_gwnet_ablation_runs"

categories = [
    "Healthy grass", "Stressed grass", "Artificial turf", "Evergreen trees",
    "Deciduous trees", "Bare earth", "Water", "Residential buildings",
    "Non-residential buildings", "Roads", "Sidewalks", "Crosswalks",
    "Major thoroughfares", "Highways", "Railways", "Paved parking lots",
    "Unpaved parking lots", "Cars", "Trains", "Stadium seats",
]
colors = [
    "#2E8B57", "#7CFC00", "#00CED1", "#006400", "#228B22",
    "#8B4513", "#0000FF", "#FFD700", "#FF8C00", "#808080",
    "#D3D3D3", "#FFFFFF", "#A9A9A9", "#696969", "#800080",
    "#FF1493", "#CD853F", "#FF0000", "#8A2BE2", "#00BFFF",
]
cmap = ListedColormap(["#000000"] + colors)

CLASS_NAMES = categories
CLASS_COLORS = colors

# Zero-based semantic groups fixed before training. These lists are not chosen
# from Houston 2018 test accuracy.
FOCUS_IDS = [9, 10, 11, 12, 13, 14, 15, 16]
URBAN_IDS = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

ABLATION_ORDER = [
    "full",
    "no_cdr",
    "no_wavelet",
    "no_strip",
    "no_urban",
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
        "bounded_residual": True,
    },
    "no_cdr": {
        "label": "w/o CDR correction",
        "disabled_factor": "Cross-modal discrepancy residual + regularizer",
        "cdr_enabled": False,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": True,
    },
    "no_wavelet": {
        "label": "w/o graph-wavelet residual",
        "disabled_factor": "Metric graph-wavelet residual",
        "cdr_enabled": True,
        "wavelet_enabled": False,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": True,
    },
    "no_strip": {
        "label": "w/o orientation-strip residual",
        "disabled_factor": "Orientation-adaptive strip residual",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": False,
        "urban_enabled": True,
        "bounded_residual": True,
    },
    "no_urban": {
        "label": "w/o urban conditional branch",
        "disabled_factor": "Urban auxiliary loss + mass-preserving conditional fusion",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": False,
        "bounded_residual": True,
    },
    "unbounded_residual": {
        "label": "Positive unbounded residual amplitudes",
        "disabled_factor": "Sigmoid upper bound on CDR/wavelet/strip amplitudes",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": False,
    },
}


def configure_factor_ablation(args, name: str):
    """Create one isolated, predeclared factor-ablation configuration."""
    if name not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation '{name}'. Choices: {ABLATION_ORDER}")
    config = ABLATION_CONFIGS[name]
    out = copy.deepcopy(args)
    out.ablation_variant = name
    # The formal Houston 2018 model always uses the selected no-center trunk.
    # Factor ablations must never silently switch this trunk.
    out.ablation = "no_center"
    out.cdr_enabled = bool(config["cdr_enabled"])
    out.wavelet_enabled = bool(config["wavelet_enabled"])
    out.strip_enabled = bool(config["strip_enabled"])
    out.urban_enabled = bool(config["urban_enabled"])
    out.bounded_residual = bool(config["bounded_residual"])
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



def load_mat_array(path: str, key: Optional[str] = None) -> np.ndarray:
    variables = [key] if key else None
    mat = sio.loadmat(path, variable_names=variables)
    if key and key in mat:
        return np.asarray(mat[key])
    return np.asarray(find_first_numeric_array(mat))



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

def _extract_hsi_zip_if_needed(data_root: str) -> str:
    mat_path = os.path.join(data_root, "houston_hsi.mat")
    if os.path.exists(mat_path):
        return mat_path
    zip_path = os.path.join(data_root, "houston_hsi.zip")
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Missing {mat_path} (and no houston_hsi.zip fallback was found).")
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = [m for m in archive.infolist() if os.path.basename(m.filename).lower() == "houston_hsi.mat"]
        if len(members) != 1:
            raise ValueError("houston_hsi.zip must contain exactly one houston_hsi.mat file.")
        member = members[0]
        if member.file_size > 2_000_000_000:
            raise ValueError("Refusing to extract an unexpectedly large houston_hsi.mat file.")
        with archive.open(member, "r") as source, open(mat_path, "wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    return mat_path


def _validate_coords(coords: np.ndarray, name: str, shape_hw: Tuple[int, int]) -> np.ndarray:
    coords = np.asarray(coords)
    if coords.ndim != 2 or coords.shape[1] != 2:
        if coords.ndim == 2 and coords.shape[0] == 2:
            coords = coords.T
        else:
            raise ValueError(f"{name} must be N x 2 [row, column], got {coords.shape}.")
    if not np.issubdtype(coords.dtype, np.integer):
        if not np.allclose(coords, np.round(coords)):
            raise ValueError(f"{name} contains non-integer coordinates.")
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    h, w = shape_hw
    valid = (
        (coords[:, 0] >= 0) & (coords[:, 0] < h) &
        (coords[:, 1] >= 0) & (coords[:, 1] < w)
    )
    if not bool(valid.all()):
        bad = coords[~valid][:5].tolist()
        raise ValueError(f"{name} is not zero-based [row, column]; invalid examples: {bad}")
    linear = coords[:, 0] * w + coords[:, 1]
    if len(np.unique(linear)) != len(linear):
        raise ValueError(f"{name} contains duplicate coordinates.")
    return coords


def load_houston_2018(data_root: str, protocol: str = "provided") -> Dict[str, np.ndarray]:
    paths = {
        "hsi": _extract_hsi_zip_if_needed(data_root),
        "lidar": os.path.join(data_root, "houston_lidar.mat"),
        "gt": os.path.join(data_root, "houston_gt.mat"),
        "index": os.path.join(data_root, "houston_index.mat"),
    }
    missing = [v for v in paths.values() if not os.path.exists(v)]
    if missing:
        raise FileNotFoundError(f"Missing files: {missing}")

    gt = load_mat_array(paths["gt"], "houston_gt").squeeze().astype(np.uint8, copy=False)
    if gt.ndim != 2 or gt.min() != 0 or gt.max() != 20:
        raise ValueError(f"Expected a 2-D Houston 2018 label raster with labels 0..20, got {gt.shape}, {gt.min()}..{gt.max()}.")

    hsi = ensure_hwc(load_mat_array(paths["hsi"], "houston_hsi"))
    if hsi.shape[-1] < 48:
        raise ValueError(f"Houston 2018 requires at least 48 HSI bands, got {hsi.shape}.")
    # The official data contain 48 bands. The two trailing channels in this
    # common package are statistically discontinuous from the spectrum.
    hsi = np.ascontiguousarray(hsi[..., :48])
    lidar = ensure_hwc(load_mat_array(paths["lidar"], "houston_lidar")).astype(np.float32, copy=False)

    if hsi.shape[:2] != lidar.shape[:2] or hsi.shape[:2] != gt.shape:
        raise ValueError(f"Spatial mismatch: HSI={hsi.shape}, LiDAR={lidar.shape}, gt={gt.shape}")
    if lidar.shape[-1] != 1:
        raise ValueError(f"This implementation expects the supplied one-channel LiDAR raster, got {lidar.shape}.")

    index = sio.loadmat(paths["index"], variable_names=["houston_train", "houston_test"])
    if "houston_train" not in index or "houston_test" not in index:
        raise KeyError("houston_index.mat must contain houston_train and houston_test.")
    train_coords = _validate_coords(index["houston_train"], "houston_train", gt.shape)
    test_coords = _validate_coords(index["houston_test"], "houston_test", gt.shape)
    if np.any(gt[train_coords[:, 0], train_coords[:, 1]] == 0):
        raise ValueError("houston_train contains background coordinates.")
    if np.any(gt[test_coords[:, 0], test_coords[:, 1]] == 0):
        raise ValueError("houston_test contains background coordinates.")

    protocol = str(protocol).strip().lower()
    if protocol == "provided":
        train_linear = train_coords[:, 0] * gt.shape[1] + train_coords[:, 1]
        test_linear = test_coords[:, 0] * gt.shape[1] + test_coords[:, 1]
        if np.intersect1d(train_linear, test_linear).size:
            raise ValueError("houston_train and houston_test overlap.")
    elif protocol == "canonical_1m":
        # Collapse every supplied 0.5 m training coordinate onto the odd/odd
        # center of its original 1 m cell, then remove duplicates. All remaining
        # labeled 1 m cell centers form the sensitivity-test set.
        train_coords = train_coords.copy()
        train_coords[:, 0] = 2 * (train_coords[:, 0] // 2) + 1
        train_coords[:, 1] = 2 * (train_coords[:, 1] // 2) + 1
        train_linear = train_coords[:, 0] * gt.shape[1] + train_coords[:, 1]
        _, first = np.unique(train_linear, return_index=True)
        train_coords = train_coords[np.sort(first)]
        train_coords = train_coords[gt[train_coords[:, 0], train_coords[:, 1]] > 0]
        canonical = np.argwhere(gt[1::2, 1::2] > 0).astype(np.int64)
        canonical[:, 0] = 2 * canonical[:, 0] + 1
        canonical[:, 1] = 2 * canonical[:, 1] + 1
        train_linear = train_coords[:, 0] * gt.shape[1] + train_coords[:, 1]
        canonical_linear = canonical[:, 0] * gt.shape[1] + canonical[:, 1]
        test_coords = canonical[~np.isin(canonical_linear, train_linear)]
    else:
        raise ValueError("--protocol must be 'provided' or 'canonical_1m'.")

    tr = np.zeros_like(gt, dtype=np.uint8)
    ts = np.zeros_like(gt, dtype=np.uint8)
    tr[train_coords[:, 0], train_coords[:, 1]] = gt[train_coords[:, 0], train_coords[:, 1]]
    ts[test_coords[:, 0], test_coords[:, 1]] = gt[test_coords[:, 0], test_coords[:, 1]]
    return {
        "hsi": hsi, "lidar": lidar, "gt": gt, "tr": tr, "ts": ts,
        "train_coords": train_coords, "test_coords": test_coords,
        "protocol": protocol,
    }



def fit_standardize_train_only(x: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_pixels = np.asarray(x[train_mask > 0], dtype=np.float32)
    mean = train_pixels.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    std = train_pixels.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) + 1e-6
    out = np.empty(x.shape, dtype=np.float32)
    for row0 in range(0, x.shape[0], 32):
        row1 = min(x.shape[0], row0 + 32)
        block = np.asarray(x[row0:row1], dtype=np.float32)
        out[row0:row1] = (block - mean) / std
    return out, mean, std



def fit_pca_train_only(hsi_norm: np.ndarray, train_mask: np.ndarray, n_components: int) -> Tuple[np.ndarray, PCA]:
    train_pixels = hsi_norm[train_mask > 0]
    n_components = min(n_components, train_pixels.shape[1])
    pca = PCA(n_components=n_components, svd_solver="full", whiten=False)
    pca.fit(train_pixels)
    h, w, c = hsi_norm.shape
    out = np.empty((h, w, n_components), dtype=np.float32)
    for row0 in range(0, h, 32):
        row1 = min(h, row0 + 32)
        flat = hsi_norm[row0:row1].reshape(-1, c)
        out[row0:row1] = pca.transform(flat).reshape(row1 - row0, w, n_components).astype(np.float32)
    return out, pca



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


def stratified_group_train_val_split(
    tr_label: np.ndarray,
    val_ratio: float,
    seed: int,
    group_size: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split whole native-resolution cells instead of duplicated 0.5 m pixels.

    Houston 2018's distributed 0.5 m label raster contains repeated samples
    from the original 1 m grid.  A random pixel split can place replicas of the
    same native cell in both subsets.  This routine assigns every ``group_size``
    square cell wholly to train or validation and stratifies groups by their
    majority class.  Only ``houston_train`` coordinates participate.
    """
    if not (0.0 < float(val_ratio) < 1.0):
        raise ValueError("val_ratio must be in (0, 1).")
    group_size = int(group_size)
    if group_size < 1:
        raise ValueError("group_size must be positive.")

    coords, labels = mask_to_coords_labels(tr_label)
    width_groups = int(math.ceil(tr_label.shape[1] / float(group_size)))
    group_ids = (coords[:, 0] // group_size) * width_groups + (coords[:, 1] // group_size)
    unique_groups, inverse = np.unique(group_ids, return_inverse=True)
    num_classes = int(labels.max()) + 1
    group_majority = np.zeros(len(unique_groups), dtype=np.int64)
    members: List[np.ndarray] = []
    for group_index in range(len(unique_groups)):
        idx = np.flatnonzero(inverse == group_index)
        members.append(idx)
        hist = np.bincount(labels[idx], minlength=num_classes)
        group_majority[group_index] = int(np.argmax(hist))

    rng = np.random.RandomState(seed)
    val_group_indices: List[int] = []
    for cls in range(num_classes):
        candidates = np.flatnonzero(group_majority == cls)
        if len(candidates) < 2:
            raise ValueError(
                f"Class {cls + 1} has fewer than two native-cell groups; "
                "cannot form a leakage-controlled internal split."
            )
        candidates = candidates.copy()
        rng.shuffle(candidates)
        n_val = int(round(len(candidates) * float(val_ratio)))
        n_val = min(max(1, n_val), len(candidates) - 1)
        val_group_indices.extend(candidates[:n_val].tolist())

    val_group_set = set(val_group_indices)
    train_mask = np.zeros_like(tr_label, dtype=np.int64)
    val_mask = np.zeros_like(tr_label, dtype=np.int64)
    for group_index, idx in enumerate(members):
        target = val_mask if group_index in val_group_set else train_mask
        target[coords[idx, 0], coords[idx, 1]] = labels[idx] + 1

    train_groups = set(group_ids[train_mask[coords[:, 0], coords[:, 1]] > 0].tolist())
    val_groups = set(group_ids[val_mask[coords[:, 0], coords[:, 1]] > 0].tolist())
    if train_groups.intersection(val_groups):
        raise RuntimeError("Native-cell group leakage detected in the internal split.")
    for cls in range(num_classes):
        if not np.any(train_mask == cls + 1) or not np.any(val_mask == cls + 1):
            raise ValueError(f"Class {cls + 1} is missing from train or validation after grouped splitting.")
    return train_mask, val_mask



def classwise_spatial_train_val_split(
    tr_label: np.ndarray,
    val_ratio: float,
    block_size: int,
    seed: int,
    min_train_per_class: int = 16,
    min_val_per_class: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a block-disjoint diagnostic split from the supplied training set.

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
                f'Class {cls + 1} has {n_cls} training samples, insufficient for '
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

def _tempered_inverse_frequency_weights(
    counts: np.ndarray,
    power: float,
    max_ratio: float,
) -> np.ndarray:
    """Return mean-one class weights with a controlled rare/common ratio.

    Full inverse-frequency weighting is unnecessarily aggressive for the
    Houston 2018 provided split.  It gives a very large influence to small
    classes and can reduce OA on the dominant urban classes.  ``power=0.5``
    gives square-root inverse-frequency weighting; ``power=0`` disables class
    weighting.  The ratio cap is applied before mean normalization, so it is
    preserved exactly by the final scaling.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if np.any(counts < 0.0) or counts.sum() <= 0.0:
        raise ValueError("Class counts must be non-negative and contain at least one sample.")
    power = float(power)
    max_ratio = float(max_ratio)
    if not (0.0 <= power <= 1.0):
        raise ValueError("--class-weight-power must be in [0, 1].")
    if max_ratio < 1.0:
        raise ValueError("--class-weight-max-ratio must be >= 1.")

    positive = counts[counts > 0.0]
    reference = float(positive.max())
    safe_counts = np.maximum(counts, 1.0)
    weights = np.power(reference / safe_counts, power)
    weights = np.minimum(weights, max_ratio)
    weights = weights / max(float(weights.mean()), 1e-12)
    return weights.astype(np.float32)


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int,
    power: float = 0.5,
    max_ratio: float = 3.0,
) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = _tempered_inverse_frequency_weights(counts, power=power, max_ratio=max_ratio)
    return torch.tensor(weights, dtype=torch.float32)



def compute_subset_class_weights(
    labels: np.ndarray,
    class_ids: Sequence[int],
    power: float = 0.5,
    max_ratio: float = 3.0,
) -> torch.Tensor:
    subset = np.asarray(class_ids, dtype=np.int64)
    remap = {cls: i for i, cls in enumerate(subset.tolist())}
    sub_labels = np.array([remap[y] for y in labels if y in remap], dtype=np.int64)
    if len(sub_labels) == 0:
        return torch.ones(len(subset), dtype=torch.float32)
    counts = np.bincount(sub_labels, minlength=len(subset)).astype(np.float32)
    weights = _tempered_inverse_frequency_weights(counts, power=power, max_ratio=max_ratio)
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


def positive_unbounded_logit(initial: float) -> float:
    """Inverse softplus used by the matched unbounded-residual control."""
    initial = max(float(initial), 1e-6)
    return math.log(math.expm1(initial))


def residual_parameter_init(initial: float, maximum: float, bounded: bool) -> float:
    return bounded_logit(initial, maximum) if bounded else positive_unbounded_logit(initial)


def residual_amplitude(parameter: torch.Tensor, maximum: float, bounded: bool) -> torch.Tensor:
    if bounded:
        return float(maximum) * torch.sigmoid(parameter)
    return F.softplus(parameter)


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


@dataclass
class TrainArtifacts:
    best_epoch: int
    best_score: float
    best_val: EvalResult
    checkpoint_state: Optional[Dict[str, torch.Tensor]]
    history: List[Dict[str, float]]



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
    normalize_weighted_loss: bool,
    focus_ids: Sequence[int] = FOCUS_IDS,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, weight=class_weights, reduction="none", label_smoothing=label_smoothing)
    focus_mask = torch.zeros_like(labels, dtype=torch.bool)
    for cls in focus_ids:
        focus_mask = focus_mask | (labels == cls)
    sample_mult = torch.ones_like(ce)
    sample_mult[focus_mask] = sample_mult[focus_mask] * (1.0 + focus_boost)

    # Normalize by the effective target weights rather than the raw batch size.
    # This keeps the gradient scale stable when successive mini-batches contain
    # different class mixtures, which is important with imbalanced supervision.
    if normalize_weighted_loss:
        effective_weights = class_weights.index_select(0, labels) * sample_mult
        loss_main = (ce * sample_mult).sum() / effective_weights.sum().clamp_min(1e-8)
    else:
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

    Label 0 is black background. Label 1..20 follow the Houston 2018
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
    paths["per_class_csv"] = os.path.join(run_dir, "per_class_accuracy.csv")
    paths["metrics_json"] = os.path.join(run_dir, "run_metrics.json")
    paths["metrics_csv"] = os.path.join(run_dir, "run_metrics.csv")
    paths["confusion_counts_csv"] = os.path.join(run_dir, "confusion_counts_diagnostic.csv")
    paths["test_pred_map_npy"] = os.path.join(run_dir, "prediction_test_labels_map.npy")
    paths["test_compact_npz"] = os.path.join(run_dir, "prediction_test_compact.npz")
    paths["test_pred_mat"] = os.path.join(run_dir, "prediction_test_labels.mat")
    paths["artifact_index"] = os.path.join(run_dir, "artifact_index.txt")

    save_rgb_label_map(ts_label.astype(np.uint8), "Ground Truth (Official Test Pixels)", paths["gt_test_png"], with_legend=True, dpi=dpi)
    save_rgb_label_map(pred_test_img, f"Prediction on Official Test Pixels (Run {run_id})", paths["pred_test_png"], with_legend=True, dpi=dpi)
    save_rgb_map_pair(ts_label.astype(np.uint8), pred_test_img, "Ground Truth (Official Test Pixels)", f"Classification Result (Run {run_id})", paths["pair_test_png"], with_legend=False, dpi=dpi)
    save_rgb_map_pair(ts_label.astype(np.uint8), pred_test_img, "Ground Truth (Official Test Pixels)", f"Classification Result (Run {run_id})", paths["pair_test_legend_png"], with_legend=True, dpi=dpi)
    plot_per_class_bar(eval_result.per_class_acc, CLASS_NAMES[: len(eval_result.per_class_acc)], paths["per_class_png"], f"Per-class Accuracy (Run {run_id})", CLASS_COLORS[: len(eval_result.per_class_acc)])

    np.save(paths["test_pred_map_npy"], pred_test_img)
    np.savez_compressed(
        paths["test_compact_npz"],
        prediction_test_zero_based=test_pred.astype(np.uint8),
        test_coords=test_coords.astype(np.int32),
    )
    sio.savemat(paths["test_pred_mat"], {
        "prediction_test_labels_map": pred_test_img.astype(np.uint8),
        "prediction_test_zero_based": test_pred.astype(np.uint8),
        "test_coords": test_coords.astype(np.int32),
        "ts_label": ts_label.astype(np.uint8),
    }, do_compression=True)

    with open(paths["per_class_csv"], "w", encoding="utf-8") as f:
        f.write("class_id,class_name,accuracy\n")
        for i, acc in enumerate(eval_result.per_class_acc):
            f.write(f"{i + 1},{CLASS_NAMES[i]},{acc:.8f}\n")

    metrics = {
        "run_id": int(run_id),
        "OA": float(eval_result.oa),
        "AA": float(eval_result.aa),
        "Kappa": float(eval_result.kappa),
        "transportation_group": float(class_group_mean(eval_result.per_class_acc, FOCUS_IDS)),
        "urban_group": float(class_group_mean(eval_result.per_class_acc, URBAN_IDS)),
        "per_class_accuracy": {CLASS_NAMES[i]: float(eval_result.per_class_acc[i]) for i in range(len(eval_result.per_class_acc))},
    }
    with open(paths["metrics_json"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(paths["metrics_csv"], "w", encoding="utf-8") as f:
        f.write("metric,value\n")
        f.write(f"OA,{eval_result.oa:.8f}\n")
        f.write(f"AA,{eval_result.aa:.8f}\n")
        f.write(f"Kappa,{eval_result.kappa:.8f}\n")
        f.write(f"transportation_group,{metrics['transportation_group']:.8f}\n")
        f.write(f"urban_group,{metrics['urban_group']:.8f}\n")

    # Diagnostic counts only; no confusion-matrix figure is generated.
    cm = np.asarray(eval_result.conf_mat)
    with open(paths["confusion_counts_csv"], "w", encoding="utf-8") as f:
        f.write("true_class," + ",".join([f"pred_{i + 1}" for i in range(cm.shape[1])]) + "\n")
        for i, row in enumerate(cm):
            f.write(f"{i + 1}," + ",".join(str(int(v)) for v in row) + "\n")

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
    parameter_counts: Dict[str, int],
    output_dir: str,
    protocol: str,
) -> List[Dict[str, object]]:
    """Save aggregate, paired-seed, per-run, and per-class ablation tables."""
    os.makedirs(output_dir, exist_ok=True)
    ddof = 1
    full_metrics = None
    if "full" in all_results:
        full_metrics = {
            metric: np.asarray(
                [item[metric] for item in all_results["full"]], dtype=np.float64
            )
            for metric in ("oa", "aa", "kappa")
        }

    rows: List[Dict[str, object]] = []
    for name, results in all_results.items():
        values = {
            "OA": np.asarray([item["oa"] for item in results], dtype=np.float64),
            "AA": np.asarray([item["aa"] for item in results], dtype=np.float64),
            "Kappa": np.asarray([item["kappa"] for item in results], dtype=np.float64),
            "transportation": np.asarray(
                [item["transportation_group"] for item in results], dtype=np.float64
            ),
            "urban": np.asarray(
                [item["urban_group"] for item in results], dtype=np.float64
            ),
        }
        row: Dict[str, object] = {
            "variant": name,
            "label": ABLATION_CONFIGS[name]["label"],
            "disabled_factor": ABLATION_CONFIGS[name]["disabled_factor"],
            "runs": len(results),
            "parameters": int(parameter_counts[name]),
        }
        for metric, array in values.items():
            row[f"{metric}_mean"] = float(array.mean())
            row[f"{metric}_std"] = float(array.std(ddof=ddof))
        for display, key in (("OA", "oa"), ("AA", "aa"), ("Kappa", "kappa")):
            if full_metrics is None:
                row[f"{display}_drop_vs_full"] = None
                row[f"{display}_drop_std"] = None
            else:
                paired_drop = full_metrics[key] - values[display]
                row[f"{display}_drop_vs_full"] = float(paired_drop.mean())
                row[f"{display}_drop_std"] = float(paired_drop.std(ddof=ddof))
        rows.append(row)

    payload = {
        "method": "No-center global-gated adaptive CDR-GWNet",
        "dataset": "Houston 2018",
        "protocol": str(protocol),
        "reporting": "mean ± sample standard deviation over three matched seeds",
        "capacity_control": (
            "Every configuration has the same total parameter count; disabled "
            "residual paths return zero while their modules remain instantiated."
        ),
        "rows": rows,
    }
    with open(
        os.path.join(output_dir, "ablation_comparison.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    metric_fields = ["OA", "AA", "Kappa", "transportation", "urban"]
    with open(
        os.path.join(output_dir, "ablation_comparison.csv"),
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        header = ["variant", "label", "disabled_factor", "runs", "parameters"]
        for metric in metric_fields:
            header.extend([f"{metric}_mean", f"{metric}_sample_std"])
        for metric in ("OA", "AA", "Kappa"):
            header.extend([f"{metric}_drop_vs_full", f"{metric}_drop_sample_std"])
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            fields = [
                str(row["variant"]),
                str(row["label"]),
                str(row["disabled_factor"]),
                str(row["runs"]),
                str(row["parameters"]),
            ]
            for metric in metric_fields:
                fields.extend([
                    f"{float(row[f'{metric}_mean']):.8f}",
                    f"{float(row[f'{metric}_std']):.8f}",
                ])
            for metric in ("OA", "AA", "Kappa"):
                drop = row[f"{metric}_drop_vs_full"]
                drop_std = row[f"{metric}_drop_std"]
                fields.extend([
                    "" if drop is None else f"{float(drop):.8f}",
                    "" if drop_std is None else f"{float(drop_std):.8f}",
                ])
            writer.writerow(fields)

    with open(
        os.path.join(output_dir, "ablation_comparison.md"), "w", encoding="utf-8"
    ) as handle:
        handle.write(
            "# Houston 2018 CDR-GWNet Ablation\n\n"
            f"Protocol: `{protocol}`. Three matched seeds; all dispersions are "
            "sample standard deviations (`ddof=1`).\n\n"
            "| Variant | OA | AA | Kappa | Transportation | Urban | OA drop vs full |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
        )
        for row in rows:
            drop = row["OA_drop_vs_full"]
            drop_text = "n/a" if drop is None else f"{float(drop):.4f}"
            handle.write(
                f"| {row['variant']} | "
                f"{float(row['OA_mean']):.4f} ± {float(row['OA_std']):.4f} | "
                f"{float(row['AA_mean']):.4f} ± {float(row['AA_std']):.4f} | "
                f"{float(row['Kappa_mean']):.4f} ± {float(row['Kappa_std']):.4f} | "
                f"{float(row['transportation_mean']):.4f} ± {float(row['transportation_std']):.4f} | "
                f"{float(row['urban_mean']):.4f} ± {float(row['urban_std']):.4f} | "
                f"{drop_text} |\n"
            )

    with open(
        os.path.join(output_dir, "ablation_run_metrics.csv"), "w", encoding="utf-8"
    ) as handle:
        handle.write(
            "variant,run_id,seed,OA,AA,Kappa,transportation,urban\n"
        )
        for name, results in all_results.items():
            for run_id, item in enumerate(results, start=1):
                handle.write(
                    f"{name},{run_id},{item['seed']},"
                    f"{item['oa']:.8f},{item['aa']:.8f},{item['kappa']:.8f},"
                    f"{item['transportation_group']:.8f},{item['urban_group']:.8f}\n"
                )

    with open(
        os.path.join(output_dir, "ablation_per_class.csv"), "w", encoding="utf-8"
    ) as handle:
        handle.write("variant,class_id,class_name,mean,sample_std\n")
        for name, results in all_results.items():
            values = np.stack([item["per_class"] for item in results], axis=0)
            for class_id, class_name in enumerate(CLASS_NAMES):
                handle.write(
                    f"{name},{class_id + 1},{class_name},"
                    f"{values[:, class_id].mean():.8f},"
                    f"{values[:, class_id].std(ddof=ddof):.8f}\n"
                )

    with open(
        os.path.join(output_dir, "learned_global_gates.csv"),
        "w",
        encoding="utf-8",
    ) as handle:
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
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    colors_plot = {"OA": "#2E86AB", "AA": "#F18F01", "Kappa": "#3B8C6E"}
    offsets = {"OA": -0.18, "AA": 0.0, "Kappa": 0.18}
    for metric in ("OA", "AA", "Kappa"):
        means = np.asarray(
            [float(row[f"{metric}_mean"]) for row in rows], dtype=np.float64
        )
        stds = np.asarray(
            [float(row[f"{metric}_std"]) for row in rows], dtype=np.float64
        )
        ax.errorbar(
            x + offsets[metric],
            means,
            yerr=stds,
            fmt="o",
            capsize=4,
            markersize=6,
            linewidth=1.6,
            color=colors_plot[metric],
            label=metric,
        )
    all_means = [
        float(row[f"{metric}_mean"])
        for row in rows
        for metric in ("OA", "AA", "Kappa")
    ]
    lower = max(0.0, min(all_means) - 0.025)
    upper = min(1.0, max(all_means) + 0.015)
    ax.set_ylim(lower, upper if upper > lower else min(1.0, lower + 0.05))
    ax.set_xticks(x)
    ax.set_xticklabels([str(row["variant"]) for row in rows], rotation=18)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Houston 2018 CDR-GWNet Ablation ({protocol}; Mean ± Sample Std)"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "ablation_comparison.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    return rows



def maybe_run_diagnostic_cv(
    args,
    data: Dict[str, np.ndarray],
    device: torch.device,
    base_seed: int,
) -> None:
    """Optional internal diagnostic only.

    This is deliberately OFF by default. The selected Houston 2018 protocol
    trains on houston_train and evaluates on houston_test. Spatial CV is useful for
    detecting leakage or overfitting, but it is not the benchmark score.  In
    particular, strict patch-overlap-free CV is much harder than the official
    test set and should not be forced to reach the same OA.
    """
    hsi = data["hsi"]
    lidar = data["lidar"]
    tr_label = data["tr"]
    gt = data["gt"]
    ts_label = data["ts"]
    num_classes = len(CLASS_NAMES)

    print("\n" + "=" * 80)
    print("[OPTIONAL DIAGNOSTIC] spatial CV on houston_train only; not used for final evaluation")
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
            save_checkpoint=False,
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
                 enabled: bool = True, bounded: bool = True):
        super().__init__()
        self.enabled = bool(enabled)
        self.bounded = bool(bounded)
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
            residual_parameter_init(residual_init, residual_max, self.bounded),
            dtype=torch.float32,
        ))
        self.norm = nn.BatchNorm2d(hidden_ch)
        self.act = nn.GELU()

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.residual_logit.new_zeros(())
        return residual_amplitude(self.residual_logit, self.residual_max, self.bounded)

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
        bounded: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.bounded = bool(bounded)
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
            residual_parameter_init(residual_init, residual_max, self.bounded),
            dtype=torch.float32,
        ))
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path)

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.residual_logit.new_zeros(())
        return residual_amplitude(self.residual_logit, self.residual_max, self.bounded)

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
    """Base concatenation plus a bounded discrepancy-aware correction."""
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
        super().__init__()
        self.enabled = bool(enabled)
        self.bounded = bool(bounded)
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
            residual_parameter_init(residual_init, residual_max, self.bounded),
            dtype=torch.float32,
        ))

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.residual_logit.new_zeros(())
        return residual_amplitude(self.residual_logit, self.residual_max, self.bounded)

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
    """One hard global gate and a one-sided RMS residual controller."""
    def __init__(
        self,
        residual_init: float,
        residual_max: float,
        *,
        enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__()
        if residual_init <= 0.0 or residual_max <= residual_init:
            raise ValueError("Require 0 < residual_init < residual_max.")
        self.enabled = bool(enabled)
        self.bounded = bool(bounded)
        self.residual_max = float(residual_max)
        self.residual_logit = nn.Parameter(torch.tensor(
            residual_parameter_init(
                residual_init, residual_max, self.bounded
            ),
            dtype=torch.float32,
        ))
        self.gate_logit = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.progress = 1.0

    def set_progress(self, value: float) -> None:
        self.progress = float(min(1.0, max(0.0, value)))

    def amplitude(self) -> torch.Tensor:
        return residual_amplitude(
            self.residual_logit, self.residual_max, self.bounded
        )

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
    def __init__(
        self, in_ch: int, hidden_ch: int, patch_size: int,
        supports_m: Sequence[float], gsd_m: float,
        residual_init: float = 0.03, residual_max: float = 0.20,
        enabled: bool = True, bounded: bool = True,
    ):
        super().__init__(
            in_ch, hidden_ch, patch_size, supports_m, gsd_m,
            residual_init=residual_init, residual_max=residual_max,
            enabled=True, bounded=True,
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
        base = x + self.local_bypass(x)
        if not self.enabled:
            return self.act(self.norm(base))
        nodes = x.flatten(2).transpose(1, 2).contiguous()
        waves = self.op(nodes)
        center = nodes[:, self.center_idx, :]
        attn = torch.softmax(self.scale_gate(center), dim=-1)
        acc = 0.0
        for i, (wave, linear) in enumerate(zip(waves, self.linears)):
            acc = acc + attn[:, i].view(b, 1, 1) * linear(wave)
        wavelet = self.wavelet_out(
            acc.transpose(1, 2).reshape(b, c, h, w)
        )
        return self.act(self.norm(self.residual(base, wavelet)))


class GlobalGatedOrientationStripMixer(OrientationAdaptiveStripMixer):
    def __init__(
        self, in_ch: int, out_ch: int, strip_k: int = 5,
        drop_path: float = 0.0, residual_init: float = 0.03,
        residual_max: float = 0.20, enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__(
            in_ch, out_ch, strip_k=strip_k, drop_path=drop_path,
            residual_init=residual_init, residual_max=residual_max,
            enabled=True, bounded=True,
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
        weights = torch.softmax(
            self.orientation_gate(
                torch.cat([scalar, gx.abs(), gy.abs()], dim=1)
            ),
            dim=1,
        )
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
    def __init__(
        self, hsi_ch: int, lidar_ch: int, out_ch: int,
        residual_init: float = 0.03, residual_max: float = 0.25,
        enabled: bool = True, bounded: bool = True,
    ):
        super().__init__(
            hsi_ch, lidar_ch, out_ch,
            residual_init=residual_init, residual_max=residual_max,
            enabled=True, bounded=True,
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
            return base, {
                "h_center": center,
                "l_center": center,
                "stats": zeros,
                "agreement": base.new_ones((batch,)),
                "heterogeneity_index": base.new_zeros((batch,)),
                "reliability_mean": base.new_full((batch,), 0.5),
                "cdr_gate_mean": base.new_zeros((batch,)),
            }
        h = self.h_proj(hsi.detach())
        l = self.l_proj(lidar.detach())
        h_mu, l_mu = h.mean((2, 3)), l.mean((2, 3))
        h_std = torch.sqrt(h.var((2, 3), unbiased=False) + 1e-6)
        l_std = torch.sqrt(l.var((2, 3), unbiased=False) + 1e-6)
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
        local_gap = local_delta.mean((1, 2, 3))
        global_gap = stats.abs().mean(1)
        return fused, {
            "h_center": h[:, :, cy, cx],
            "l_center": l[:, :, cy, cx],
            "stats": stats,
            "agreement": torch.exp(-local_gap.detach()),
            "heterogeneity_index": local_gap + global_gap,
            "reliability_mean": reliability.mean((1, 2, 3)),
            "cdr_gate_mean": self.gate_activity().expand(h.shape[0]),
        }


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
                 bounded_residual=True,
                 ablation='full'):
        super().__init__()
        self.ablation = str(ablation)
        self.cdr_enabled = bool(cdr_enabled)
        self.wavelet_enabled = bool(wavelet_enabled)
        self.strip_enabled = bool(strip_enabled)
        self.urban_enabled = bool(urban_enabled)
        self.bounded_residual = bool(bounded_residual)
        # Fixed formal trunk for every factor ablation. Switching back to
        # HSIStem here would confound the contribution being measured.
        self.hsi_stem = PlainHSIStem(hsi_channels, pca_channels, base_ch)
        self.lidar_stem = PlainLiDARStem(lidar_ch)

        hsi_ch = base_ch * 2
        fused_ch = hsi_ch + lidar_ch
        self.hetero = GlobalGatedCDRFusion(
            hsi_ch, lidar_ch, fused_ch,
            residual_init=cdr_residual_init,
            residual_max=cdr_residual_max,
            enabled=self.cdr_enabled,
            bounded=self.bounded_residual,
        )
        self.graph = GlobalGatedGraphWaveletFusion(
            fused_ch, graph_ch, patch_size, wavelet_supports_m, gsd_m,
            residual_init=wavelet_residual_init,
            residual_max=wavelet_residual_max,
            enabled=self.wavelet_enabled,
            bounded=self.bounded_residual,
        )

        strip_in_ch = fused_ch + graph_ch
        self.urban_strip = GlobalGatedOrientationStripMixer(
            strip_in_ch, urban_ch, strip_k=strip_k, drop_path=drop_path,
            residual_init=strip_residual_init,
            residual_max=strip_residual_max,
            enabled=self.strip_enabled,
            bounded=self.bounded_residual,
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
            bounded_logit(urban_mix_init, urban_mix_max),
            dtype=torch.float32,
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

    def fuse_urban_conditionals(self, logits: torch.Tensor, urban_logits: torch.Tensor) -> torch.Tensor:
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
    gsd_m = float(getattr(args, 'gsd_m', 0.5))
    supports = _parse_metric_supports(getattr(args, 'wavelet_supports_m', None), [1.0, 2.0, 4.0, 6.0])
    cls = SlimWaveletHoustonNet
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
            bounded_residual=bool(getattr(args, 'bounded_residual', True)),
            ablation=getattr(args, 'ablation', 'full'),
        )
    return _builder


# =============================================================================
# Performance Revision: shared scene cache, tensor-native augmentation, CUDA AMP,
# and platform-aware data loading.  These definitions intentionally supersede
# the corresponding baseline helpers above while preserving the benchmark
# protocol: houston_train only for preprocessing/training and houston_test only
# for final evaluation and map export.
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
    hsi_norm: Optional[np.ndarray]
    pca_hsi: Optional[np.ndarray]
    lidar_norm: Optional[np.ndarray]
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
    # The padded cache owns the only scene-sized float32 copies needed after
    # preprocessing. Releasing the unpadded arrays saves roughly 1.8 GiB on the
    # 1202 x 4768 Houston 2018 raster.
    del hsi_norm, pca_hsi, lidar_norm
    gc.collect()
    return PreparedScene(None, None, None, pca_model, cache)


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
    hsi_noise_std: float = 0.004,
    lidar_noise_std: float = 0.004,
    hsi_noise_prob: float = 0.35,
    lidar_noise_prob: float = 0.20,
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

    hsi_noise_mask = (torch.rand(batch, 1, 1, 1, device=device) < float(hsi_noise_prob)).to(raw_hsi.dtype)
    lidar_noise_mask = (torch.rand(batch, 1, 1, 1, device=device) < float(lidar_noise_prob)).to(lidar.dtype)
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


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
):
    """Linear warm-up followed by cosine decay, with no network modification."""
    total_epochs = max(1, int(total_epochs))
    warmup_epochs = max(0, min(int(warmup_epochs), total_epochs - 1))
    min_lr_ratio = float(min_lr_ratio)
    if not (0.0 < min_lr_ratio <= 1.0):
        raise ValueError("--min-lr-ratio must be in (0, 1].")

    def lr_factor(step: int) -> float:
        step = int(step)
        if warmup_epochs > 0 and step < warmup_epochs:
            return float(step + 1) / float(warmup_epochs)
        decay_steps = max(1, total_epochs - warmup_epochs)
        progress = min(1.0, max(0.0, float(step - warmup_epochs) / float(decay_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)


def validation_selection_score(result: EvalResult, metric: str) -> float:
    """Training-only checkpoint score; test labels are never consulted."""
    metric = str(metric).lower()
    if metric == "oa":
        # Tiny deterministic tie breakers do not change the OA-led objective.
        return float(result.oa + 1e-3 * result.kappa + 1e-4 * result.aa)
    if metric == "oa_kappa":
        return float(result.oa + 0.20 * result.kappa + 0.05 * result.aa)
    if metric == "balanced":
        return float(result.oa + 0.25 * result.kappa + 0.15 * result.aa)
    raise ValueError(f"Unknown --selection-metric={metric}")


TRAINING_PROFILES: Dict[str, Dict[str, float]] = {
    # Exact training-side defaults of the supplied Houston 2018 CDR script.
    "original": {
        "lr": 1.0e-3, "weight_decay": 4.0e-4, "warmup_epochs": 0,
        "ema_decay": 0.996, "label_smoothing": 0.04,
        "focus_boost": 0.10, "urban_aux_w": 0.08, "urban_alpha": 0.05,
        "class_weight_power": 1.0, "urban_class_weight_power": 1.0,
        "class_weight_max_ratio": 64.0,
        "normalize_weighted_loss": 0.0,
        "hetero_loss_w": 0.02, "hetero_warmup_epochs": 0,
        "hsi_noise_std": 0.008, "lidar_noise_std": 0.008,
        "hsi_noise_prob": 0.50, "lidar_noise_prob": 0.25,
    },
    # A plain-CE profile motivated by standard single-model baselines.
    "plain": {
        "lr": 5.0e-4, "weight_decay": 2.0e-4, "warmup_epochs": 5,
        "ema_decay": 0.997, "label_smoothing": 0.01,
        "focus_boost": 0.0, "urban_aux_w": 0.03, "urban_alpha": 0.03,
        "class_weight_power": 0.0, "urban_class_weight_power": 0.0,
        "class_weight_max_ratio": 1.0,
        "normalize_weighted_loss": 1.0,
        "hetero_loss_w": 0.008, "hetero_warmup_epochs": 20,
        "hsi_noise_std": 0.004, "lidar_noise_std": 0.004,
        "hsi_noise_prob": 0.35, "lidar_noise_prob": 0.20,
    },
    # A moderate imbalance-aware profile between the two extremes.
    "tempered": {
        "lr": 3.0e-4, "weight_decay": 2.0e-4, "warmup_epochs": 8,
        "ema_decay": 0.997, "label_smoothing": 0.01,
        "focus_boost": 0.0, "urban_aux_w": 0.03, "urban_alpha": 0.03,
        "class_weight_power": 0.50, "urban_class_weight_power": 0.35,
        "class_weight_max_ratio": 3.0,
        "normalize_weighted_loss": 1.0,
        "hetero_loss_w": 0.008, "hetero_warmup_epochs": 20,
        "hsi_noise_std": 0.004, "lidar_noise_std": 0.004,
        "hsi_noise_prob": 0.35, "lidar_noise_prob": 0.20,
    },
}


def parse_training_profile_names(value: str) -> List[str]:
    names = [token.strip().lower() for token in str(value).split(",") if token.strip()]
    if not names:
        raise ValueError("--training-profiles cannot be empty.")
    unknown = [name for name in names if name not in TRAINING_PROFILES]
    if unknown:
        raise ValueError(f"Unknown training profile(s): {unknown}; choices={sorted(TRAINING_PROFILES)}")
    return list(dict.fromkeys(names))


def apply_training_profile(args, name: str) -> Dict[str, float]:
    profile = dict(TRAINING_PROFILES[str(name).lower()])
    for key, value in profile.items():
        setattr(args, key, value)
    args.active_training_profile = str(name).lower()
    return profile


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
    focus_ids,
    normalize_weighted_loss,
    epoch,
    hetero_warmup_epochs,
    hsi_noise_std,
    lidar_noise_std,
    hsi_noise_prob,
    lidar_noise_prob,
    *,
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
        raw_hsi, pca_hsi, lidar = batch_patch_augment(
            raw_hsi,
            pca_hsi,
            lidar,
            hsi_noise_std=hsi_noise_std,
            lidar_noise_std=lidar_noise_std,
            hsi_noise_prob=hsi_noise_prob,
            lidar_noise_prob=lidar_noise_prob,
        )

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
                normalize_weighted_loss=normalize_weighted_loss,
                focus_ids=focus_ids,
            )
            hetero_w = float(getattr(model, "hetero_loss_w", 0.0))
            if hetero_w > 0.0:
                if int(hetero_warmup_epochs) > 0:
                    hetero_w *= min(1.0, float(epoch) / float(hetero_warmup_epochs))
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
def evaluate_single_state(
    state: Dict[str, torch.Tensor],
    model_builder,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> EvalResult:
    """Evaluate exactly one CDR-GWNet checkpoint with one forward pass per patch."""
    model = model_builder().to(device)
    try:
        model.load_state_dict(state, strict=True)
        return evaluate(
            model,
            loader,
            device,
            num_classes,
            tta=False,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def predict_single_state(
    state: Dict[str, torch.Tensor],
    model_builder,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prediction counterpart of :func:`evaluate_single_state`."""
    model = model_builder().to(device)
    try:
        model.load_state_dict(state, strict=True)
        logits, labels = infer_logits(
            model,
            loader,
            device,
            tta=False,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        return logits.argmax(axis=1).astype(np.int64), labels.astype(np.int64)
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.no_grad()
def infer_single_state_logits(
    state: Dict[str, torch.Tensor],
    model_builder,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return logits from one checkpoint without retaining a GPU model."""
    model = model_builder().to(device)
    try:
        model.load_state_dict(state, strict=True)
        return infer_logits(
            model,
            loader,
            device,
            tta=False,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    x = x - np.max(x, axis=1, keepdims=True)
    np.exp(x, out=x)
    x /= np.maximum(x.sum(axis=1, keepdims=True), 1e-12)
    return x


def fuse_two_expert_probabilities(
    global_logits: np.ndarray,
    specialist_logits: np.ndarray,
    weak_ids: Sequence[int],
    base_specialist_weight: float,
    weak_specialist_weight: float,
) -> np.ndarray:
    """Class-aware probability fusion for two identically structured experts.

    Non-weak classes use ``base_specialist_weight``.  Weak classes, identified
    only on the training holdout, may use a larger specialist weight.  The
    resulting non-negative scores are normalized before structured refinement.
    """
    p_global = _softmax_numpy(global_logits)
    p_specialist = _softmax_numpy(specialist_logits)
    weights = np.full((1, p_global.shape[1]), float(base_specialist_weight), dtype=np.float32)
    valid_weak = [int(i) for i in weak_ids if 0 <= int(i) < p_global.shape[1]]
    if valid_weak:
        weights[:, valid_weak] = float(weak_specialist_weight)
    fused = (1.0 - weights) * p_global + weights * p_specialist
    fused /= np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(fused, dtype=np.float32)


def _fusion_objective(result: EvalResult, weak_ids: Sequence[int]) -> float:
    weak_mean = class_group_mean(result.per_class_acc, weak_ids)
    bottom_count = max(1, int(math.ceil(math.sqrt(len(result.per_class_acc)))))
    bottom_mean = float(np.mean(np.sort(result.per_class_acc)[:bottom_count]))
    return float(result.oa + 0.20 * result.kappa + 0.08 * result.aa + 0.04 * weak_mean + 0.02 * bottom_mean)


def _passes_validation_guard(
    candidate: EvalResult,
    reference: EvalResult,
    weak_ids: Sequence[int],
    max_nonweak_mean_drop: float,
    max_any_class_drop: float,
) -> bool:
    weak = set(int(i) for i in weak_ids)
    nonweak = [i for i in range(len(reference.per_class_acc)) if i not in weak]
    if nonweak:
        mean_drop = float(np.mean(reference.per_class_acc[nonweak]) - np.mean(candidate.per_class_acc[nonweak]))
        if mean_drop > float(max_nonweak_mean_drop):
            return False
    class_drop = reference.per_class_acc - candidate.per_class_acc
    return bool(np.max(class_drop) <= float(max_any_class_drop))


def select_two_expert_fusion(
    global_logits: np.ndarray,
    specialist_logits: np.ndarray,
    labels: np.ndarray,
    weak_ids: Sequence[int],
    num_classes: int,
    max_nonweak_mean_drop: float,
    max_any_class_drop: float,
) -> Tuple[Dict[str, float], np.ndarray, EvalResult]:
    """Select two-expert weights on houston_train's holdout only."""
    reference_scores = _softmax_numpy(global_logits)
    reference = compute_metrics(labels, reference_scores.argmax(axis=1), num_classes)
    best_cfg = {"base_weight": 0.0, "weak_weight": 0.0}
    best_scores = reference_scores
    best_result = reference
    best_key = (_fusion_objective(reference, weak_ids), 0.0, 0.0)

    base_grid = (0.0, 0.15, 0.25, 0.35, 0.50)
    weak_grid = (0.0, 0.25, 0.50, 0.75, 1.00)
    for base_weight in base_grid:
        for weak_weight in weak_grid:
            if weak_weight + 1e-12 < base_weight:
                continue
            scores = fuse_two_expert_probabilities(
                global_logits,
                specialist_logits,
                weak_ids,
                base_weight,
                weak_weight,
            )
            result = compute_metrics(labels, scores.argmax(axis=1), num_classes)
            if not _passes_validation_guard(
                result,
                reference,
                weak_ids,
                max_nonweak_mean_drop=max_nonweak_mean_drop,
                max_any_class_drop=max_any_class_drop,
            ):
                continue
            # Accuracy dominates.  A smaller specialist contribution breaks ties.
            key = (
                _fusion_objective(result, weak_ids),
                -float(base_weight + weak_weight),
                float(result.oa),
            )
            if key > best_key:
                best_key = key
                best_cfg = {"base_weight": float(base_weight), "weak_weight": float(weak_weight)}
                best_scores = scores
                best_result = result
    return best_cfg, best_scores, best_result


def _scene_center_features(
    prepared: PreparedScene,
    coords: np.ndarray,
    pca_dims: int,
    feature_mean: Optional[np.ndarray] = None,
    feature_std: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract PCA-HSI and LiDAR center features from the shared scene cache."""
    coords = np.asarray(coords, dtype=np.int64)
    radius = int(prepared.cache.radius)
    rows = coords[:, 0] + radius
    cols = coords[:, 1] + radius
    dims = max(1, min(int(pca_dims), prepared.cache.pca_pad.shape[-1]))
    hsi = np.asarray(prepared.cache.pca_pad[rows, cols, :dims], dtype=np.float32)
    lidar = np.asarray(prepared.cache.lidar_pad[rows, cols, :1], dtype=np.float32)
    features = np.concatenate([hsi, lidar], axis=1)
    if feature_mean is None or feature_std is None:
        feature_mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
        feature_std = features.std(axis=0, dtype=np.float64).astype(np.float32)
        feature_std = np.maximum(feature_std, 1e-4)
    normalized = (features - feature_mean[None, :]) / feature_std[None, :]
    return np.ascontiguousarray(normalized, dtype=np.float32), feature_mean, feature_std


def multiscale_crf_refine(
    probabilities: np.ndarray,
    coords: np.ndarray,
    features: np.ndarray,
    shape_hw: Tuple[int, int],
    weak_ids: Sequence[int],
    strength: float,
    confidence_gate: float,
    steps: int,
    radii: Sequence[int],
    sigma_hsi: float,
    sigma_lidar: float,
    sigma_spatial: float,
) -> np.ndarray:
    """Memory-bounded three-scale Gaussian mean-field probability refinement.

    The update follows a Potts-compatible CRF mean-field step.  It uses an
    appearance kernel over training-standardized PCA-HSI/LiDAR center features
    plus a spatial smoothness kernel.  Only low-confidence pixels whose top-two
    candidates contain a training-identified weak class are updated.  All other
    probabilities are bitwise preserved, preventing indiscriminate smoothing.
    """
    q = np.ascontiguousarray(probabilities, dtype=np.float32).copy()
    if float(strength) <= 0.0 or int(steps) <= 0 or len(q) == 0:
        return q
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    features = np.ascontiguousarray(features, dtype=np.float32)
    h, w = int(shape_hw[0]), int(shape_hw[1])
    linear = coords[:, 0] * w + coords[:, 1]
    index_map = np.full(h * w, -1, dtype=np.int32)
    index_map[linear] = np.arange(len(coords), dtype=np.int32)

    confidence = q.max(axis=1)
    top_two = np.argpartition(q, kth=q.shape[1] - 2, axis=1)[:, -2:]
    weak_mask = np.isin(top_two, np.asarray(list(weak_ids), dtype=np.int64)).any(axis=1)
    candidate_ids = np.flatnonzero(weak_mask & (confidence <= float(confidence_gate))).astype(np.int64)
    if len(candidate_ids) == 0:
        return q

    candidate_coords = coords[candidate_ids]
    candidate_features = features[candidate_ids]
    max_radius = float(max(max(int(r) for r in radii), 1))
    sigma_hsi = max(float(sigma_hsi), 1e-3)
    sigma_lidar = max(float(sigma_lidar), 1e-3)
    sigma_spatial = max(float(sigma_spatial), 1e-3)
    unary = np.log(np.maximum(q[candidate_ids], 1e-8))
    hsi_dims = max(1, features.shape[1] - 1)

    for _ in range(int(steps)):
        message = np.zeros((len(candidate_ids), q.shape[1]), dtype=np.float32)
        normalizer = np.zeros(len(candidate_ids), dtype=np.float32)
        for radius in tuple(int(r) for r in radii):
            spatial_distance = float(radius) / max_radius
            smooth_kernel = math.exp(-0.5 * (spatial_distance / sigma_spatial) ** 2)
            for dy, dx in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
                nr = candidate_coords[:, 0] + dy
                nc = candidate_coords[:, 1] + dx
                valid = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
                neighbor = np.full(len(candidate_ids), -1, dtype=np.int32)
                neighbor[valid] = index_map[nr[valid] * w + nc[valid]]
                valid &= neighbor >= 0
                ids = np.flatnonzero(valid)
                if len(ids) == 0:
                    continue
                nb = neighbor[ids].astype(np.int64, copy=False)
                delta = candidate_features[ids] - features[nb]
                d_hsi = np.mean(delta[:, :hsi_dims] ** 2, axis=1)
                d_lidar = delta[:, -1] ** 2
                appearance = np.exp(
                    -0.5 * d_hsi / (sigma_hsi ** 2)
                    -0.5 * d_lidar / (sigma_lidar ** 2)
                    -0.5 * (spatial_distance / sigma_spatial) ** 2
                ).astype(np.float32)
                kernel = (0.80 * appearance + 0.20 * smooth_kernel).astype(np.float32, copy=False)
                message[ids] += kernel[:, None] * q[nb]
                normalizer[ids] += kernel
        valid_message = normalizer > 1e-8
        if not bool(valid_message.any()):
            break
        averaged = message[valid_message] / normalizer[valid_message, None]
        updated_logits = unary[valid_message] + float(strength) * averaged
        q[candidate_ids[valid_message]] = _softmax_numpy(updated_logits)
    return q


def select_multiscale_crf(
    fused_scores: np.ndarray,
    labels: np.ndarray,
    coords: np.ndarray,
    features: np.ndarray,
    shape_hw: Tuple[int, int],
    weak_ids: Sequence[int],
    num_classes: int,
    args,
) -> Tuple[Dict[str, object], np.ndarray, EvalResult]:
    """Select CRF strength/gate on the training holdout; zero is a candidate."""
    reference = compute_metrics(labels, fused_scores.argmax(axis=1), num_classes)
    best_scores = fused_scores
    best_result = reference
    best_cfg: Dict[str, object] = {
        "strength": 0.0,
        "confidence_gate": 0.0,
        "steps": int(args.crf_steps),
        "radii": list(args.resolved_crf_radii),
    }
    best_key = (_fusion_objective(reference, weak_ids), 0.0)
    for strength in (0.20, 0.40, 0.60, 0.80):
        for confidence_gate in (0.70, 0.80, 0.90, 0.97):
            scores = multiscale_crf_refine(
                fused_scores,
                coords,
                features,
                shape_hw,
                weak_ids,
                strength=strength,
                confidence_gate=confidence_gate,
                steps=args.crf_steps,
                radii=args.resolved_crf_radii,
                sigma_hsi=args.crf_sigma_hsi,
                sigma_lidar=args.crf_sigma_lidar,
                sigma_spatial=args.crf_sigma_spatial,
            )
            result = compute_metrics(labels, scores.argmax(axis=1), num_classes)
            if not _passes_validation_guard(
                result,
                reference,
                weak_ids,
                max_nonweak_mean_drop=args.fusion_max_nonweak_mean_drop,
                max_any_class_drop=args.fusion_max_any_class_drop,
            ):
                continue
            key = (_fusion_objective(result, weak_ids), -float(strength * confidence_gate))
            if key > best_key:
                best_key = key
                best_scores = scores
                best_result = result
                best_cfg = {
                    "strength": float(strength),
                    "confidence_gate": float(confidence_gate),
                    "steps": int(args.crf_steps),
                    "radii": list(args.resolved_crf_radii),
                }
    return best_cfg, best_scores, best_result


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
    save_checkpoint: bool,
    *,
    prepared: Optional[PreparedScene] = None,
    scheduler_total_epochs: Optional[int] = None,
    focus_ids: Optional[Sequence[int]] = None,
) -> TrainArtifacts:
    """Train one split, reusing precomputed transforms/cache when supplied."""
    set_seed(seed)
    active_focus_ids = tuple(FOCUS_IDS if focus_ids is None else focus_ids)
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

    builder = make_builder(
        args,
        int(prepared.cache.hsi_pad.shape[-1]),
        int(prepared.cache.pca_pad.shape[-1]),
        num_classes,
    )
    model = builder().to(device)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    class_weights = compute_class_weights(
        train_labels,
        num_classes=num_classes,
        power=args.class_weight_power,
        max_ratio=args.class_weight_max_ratio,
    ).to(device)
    urban_class_weights = compute_subset_class_weights(
        train_labels,
        URBAN_IDS,
        power=args.urban_class_weight_power,
        max_ratio=args.class_weight_max_ratio,
    ).to(device)
    print(
        "[INFO] main class weights: "
        f"min={float(class_weights.min().item()):.3f}, "
        f"max={float(class_weights.max().item()):.3f}, "
        f"power={args.class_weight_power:.2f}"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_warmup_cosine_scheduler(
        optimizer,
        total_epochs=int(scheduler_total_epochs) if scheduler_total_epochs is not None else epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr_ratio=args.min_lr_ratio,
    )
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = _make_grad_scaler(enabled=bool(use_amp and amp_dtype == torch.float16))

    best_score = -1.0
    best_epoch = -1
    best_val = EvalResult(0.0, 0.0, 0.0, np.zeros(num_classes), np.zeros((num_classes, num_classes), dtype=np.int64), np.array([]), np.array([]))
    checkpoint_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []
    raw_score_history: List[float] = []

    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(
            model, train_loader, optimizer, device, ema,
            class_weights=class_weights,
            urban_class_weights=urban_class_weights,
            label_smoothing=args.label_smoothing,
            urban_aux_w=args.urban_aux_w,
            focus_boost=args.focus_boost,
            focus_ids=active_focus_ids,
            normalize_weighted_loss=bool(args.normalize_weighted_loss),
            epoch=epoch,
            hetero_warmup_epochs=args.regularizer_warmup,
            hsi_noise_std=args.hsi_noise_std,
            lidar_noise_std=args.lidar_noise_std,
            hsi_noise_prob=args.hsi_noise_prob,
            lidar_noise_prob=args.lidar_noise_prob,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            scaler=scaler,
            non_blocking=non_blocking,
        )
        scheduler.step()

        if val_loader is not None:
            eval_model = ema.shadow if ema is not None else model
            val_res = evaluate(eval_model, val_loader, device, num_classes, tta=False, use_amp=use_amp, amp_dtype=amp_dtype)
            raw_score = validation_selection_score(val_res, args.selection_metric)
            raw_score_history.append(raw_score)
            smooth_n = max(1, int(args.selection_smooth))
            score = float(np.mean(raw_score_history[-smooth_n:]))
            history.append({
                "epoch": float(epoch),
                "loss": float(loss),
                "val_oa": float(val_res.oa),
                "val_aa": float(val_res.aa),
                "val_kappa": float(val_res.kappa),
                "raw_score": float(raw_score),
                "smoothed_score": float(score),
                "lr": float(optimizer.param_groups[0]["lr"]),
            })
            first_eligible_epoch = min(int(args.min_final_epochs), int(epochs))
            if epoch >= first_eligible_epoch and score > best_score:
                best_score = score
                best_epoch = epoch
                best_val = val_res
                if save_checkpoint:
                    source = ema.shadow if ema is not None else model
                    checkpoint_state = {
                        key: value.detach().cpu().clone()
                        for key, value in source.state_dict().items()
                    }
        else:
            best_epoch = epochs
            best_score = 0.0
            history.append({
                "epoch": float(epoch),
                "loss": float(loss),
                "lr": float(optimizer.param_groups[0]["lr"]),
            })

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            lr_now = optimizer.param_groups[0]["lr"]
            if val_loader is not None:
                report_val = best_val if epoch == best_epoch else val_res
                print(
                    f"epoch {epoch:03d}/{epochs} | loss={loss:.4f} | "
                    f"val_OA={report_val.oa:.4f} | val_AA={report_val.aa:.4f} | "
                    f"val_Kappa={report_val.kappa:.4f} | "
                    f"val_transport={class_group_mean(report_val.per_class_acc, FOCUS_IDS):.4f} | lr={lr_now:.2e}"
                )
            else:
                print(f"epoch {epoch:03d}/{epochs} | loss={loss:.4f} | lr={lr_now:.2e}")

    if save_checkpoint and val_loader is None:
        source = ema.shadow if ema is not None else model
        checkpoint_state = {
            key: value.detach().cpu().clone()
            for key, value in source.state_dict().items()
        }

    # Release training objects before the next run; one checkpoint remains on CPU.
    del train_loader, val_loader, model, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return TrainArtifacts(
        best_epoch=best_epoch,
        best_score=best_score,
        best_val=best_val,
        checkpoint_state=checkpoint_state,
        history=history,
    )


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
        "method": "Global-gated adaptive CDR-GWNet factor ablation",
        "revision": (
            "dataset-level gates + one-sided RMS control + single EMA model + "
            "three-run sample statistics"
        ),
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
        "protocol": (
            f"Houston 2018 {data.get('protocol', 'provided')} split: houston_train is used for "
            "preprocessing/training; houston_test is used only for final evaluation and map export."
        ),
        "performance_contract": (
            "One independently trained EMA checkpoint per run; three runs; no specialist "
            "expert, decision fusion, CRF, snapshot ensemble, TTA, or test-label-guided adjustment."
        ),
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "experiment_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


def _legacy_two_expert_protocol_not_used(
    args,
    data: Dict[str, np.ndarray],
    device: torch.device,
    run_id: int,
    base_seed: int,
    prepared: Optional[PreparedScene] = None,
) -> Dict:
    """Deprecated compatibility path retained for old checkpoints; main() never calls it."""
    hsi, lidar = data["hsi"], data["lidar"]
    tr_label, ts_label, gt = data["tr"], data["ts"], data["gt"]
    num_classes = len(CLASS_NAMES)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_amp = bool(args.amp and device.type == "cuda")
    weak_ids: List[int] = list(FOCUS_IDS[:max(1, min(args.weak_class_count, len(FOCUS_IDS)))])
    fusion_cfg: Dict[str, float] = {"base_weight": 0.25, "weak_weight": 0.50}
    crf_cfg: Dict[str, object] = {
        "strength": 0.0,
        "confidence_gate": 0.0,
        "steps": int(args.crf_steps),
        "radii": list(args.resolved_crf_radii),
    }
    specialist_epoch = int(args.final_epochs)

    print("\n" + "#" * 88)
    print(f"[GLOBAL RUN {run_id}/{args.runs}] base_seed={base_seed}")
    if args.diagnostic_cv:
        maybe_run_diagnostic_cv(args, data, device, base_seed)

    if args.select_epochs:
        print("\n" + "=" * 80)
        print("[STAGE A] Native-cell-grouped training-profile selection; houston_test remains untouched")
        selection_seed = base_seed + 101
        selection_train, selection_val = stratified_group_train_val_split(
            tr_label,
            val_ratio=args.selection_val_ratio,
            seed=selection_seed,
            group_size=args.selection_group_size,
        )
        selection_prepared = prepare_scene(
            hsi,
            lidar,
            selection_train,
            args.pca_dim,
            args.patch_size,
        )
        profile_names = parse_training_profile_names(args.training_profiles)
        profile_runs: List[Dict[str, object]] = []
        for profile_idx, profile_name in enumerate(profile_names, start=1):
            profile_values = apply_training_profile(args, profile_name)
            print("\n" + "-" * 80)
            print(f"[TRAINING PROFILE {profile_idx}/{len(profile_names)}] {profile_name}")
            artifacts = fit_split(
                args=args,
                hsi=hsi,
                lidar=lidar,
                train_mask=selection_train,
                val_mask=selection_val,
                num_classes=num_classes,
                device=device,
                seed=selection_seed,
                epochs=args.selection_epochs,
                save_checkpoint=True,
                prepared=selection_prepared,
                scheduler_total_epochs=args.selection_epochs,
            )
            bottom_count = max(1, int(math.ceil(math.sqrt(num_classes))))
            bottom_mean = float(np.mean(np.sort(artifacts.best_val.per_class_acc)[:bottom_count]))
            robust_score = float(
                validation_selection_score(artifacts.best_val, args.selection_metric)
                + args.bottom_class_score_weight * bottom_mean
            )
            print(
                f"[PROFILE RESULT] {profile_name} | epoch={artifacts.best_epoch} | "
                f"OA={artifacts.best_val.oa:.4f} | AA={artifacts.best_val.aa:.4f} | "
                f"Kappa={artifacts.best_val.kappa:.4f} | bottom_mean={bottom_mean:.4f}"
            )
            profile_runs.append({
                "name": profile_name,
                "values": profile_values,
                "artifacts": artifacts,
                "bottom_mean": bottom_mean,
                "robust_score": robust_score,
            })

        selected_profile = max(
            profile_runs,
            key=lambda item: (
                float(item["robust_score"]),
                float(item["artifacts"].best_val.oa),
                float(item["artifacts"].best_val.aa),
            ),
        )
        selected_name = str(selected_profile["name"])
        apply_training_profile(args, selected_name)
        selected_artifacts: TrainArtifacts = selected_profile["artifacts"]  # type: ignore[assignment]
        selected_epoch = int(selected_artifacts.best_epoch)

        if selected_artifacts.checkpoint_state is None:
            raise RuntimeError("The selected global calibration run did not retain its best EMA checkpoint.")
        weak_count = max(1, min(int(args.weak_class_count), num_classes))
        weak_ids = np.argsort(selected_artifacts.best_val.per_class_acc, kind="stable")[:weak_count].astype(int).tolist()
        print(
            "[TRAIN-ONLY WEAK CLASSES] "
            + ", ".join(f"{idx + 1}:{CLASS_NAMES[idx]}" for idx in weak_ids)
        )

        specialist_args = copy.deepcopy(args)
        specialist_args.focus_boost = max(float(args.specialist_focus_boost), float(args.focus_boost))
        specialist_seed = selection_seed + 503
        print("\n" + "-" * 80)
        print(
            f"[SPECIALIST CALIBRATION] seed={specialist_seed} | epochs={selected_epoch} | "
            f"focus_boost={specialist_args.focus_boost:.3f}"
        )
        specialist_artifacts = fit_split(
            args=specialist_args,
            hsi=hsi,
            lidar=lidar,
            train_mask=selection_train,
            val_mask=selection_val,
            num_classes=num_classes,
            device=device,
            seed=specialist_seed,
            epochs=selected_epoch,
            save_checkpoint=True,
            prepared=selection_prepared,
            scheduler_total_epochs=args.selection_epochs,
            focus_ids=weak_ids,
        )
        if specialist_artifacts.checkpoint_state is None:
            raise RuntimeError("The specialist calibration run did not retain its best EMA checkpoint.")
        specialist_epoch = int(specialist_artifacts.best_epoch)

        selection_builder = make_builder(
            args,
            int(selection_prepared.cache.hsi_pad.shape[-1]),
            int(selection_prepared.cache.pca_pad.shape[-1]),
            num_classes,
        )
        selection_val_coords, selection_val_labels = mask_to_coords_labels(selection_val)
        selection_val_ds = HoustonPatchDataset(
            selection_prepared.hsi_norm,
            selection_prepared.pca_hsi,
            selection_prepared.lidar_norm,
            selection_val_coords,
            selection_val_labels,
            args.patch_size,
            augment=False,
            cache=selection_prepared.cache,
        )
        selection_val_loader = DataLoader(
            selection_val_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            drop_last=False,
            **_loader_kwargs(
                args.resolved_num_workers,
                args.pin_memory,
                args.persistent_workers,
                args.prefetch_factor,
            ),
        )
        global_val_logits, global_val_labels = infer_single_state_logits(
            selected_artifacts.checkpoint_state,
            selection_builder,
            selection_val_loader,
            device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        specialist_val_logits, specialist_val_labels = infer_single_state_logits(
            specialist_artifacts.checkpoint_state,
            selection_builder,
            selection_val_loader,
            device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        if not np.array_equal(global_val_labels, specialist_val_labels):
            raise RuntimeError("Calibration expert label orders differ.")
        fusion_cfg, fused_val_scores, fused_val_result = select_two_expert_fusion(
            global_val_logits,
            specialist_val_logits,
            global_val_labels,
            weak_ids,
            num_classes,
            max_nonweak_mean_drop=args.fusion_max_nonweak_mean_drop,
            max_any_class_drop=args.fusion_max_any_class_drop,
        )

        selection_train_coords, _ = mask_to_coords_labels(selection_train)
        _, feature_mean, feature_std = _scene_center_features(
            selection_prepared,
            selection_train_coords,
            args.crf_pca_dims,
        )
        val_features, _, _ = _scene_center_features(
            selection_prepared,
            selection_val_coords,
            args.crf_pca_dims,
            feature_mean=feature_mean,
            feature_std=feature_std,
        )
        crf_cfg, refined_val_scores, refined_val_result = select_multiscale_crf(
            fused_val_scores,
            global_val_labels,
            selection_val_coords,
            val_features,
            gt.shape,
            weak_ids,
            num_classes,
            args,
        )
        print(
            f"[TRAIN-ONLY FUSION] base_weight={fusion_cfg['base_weight']:.2f} | "
            f"weak_weight={fusion_cfg['weak_weight']:.2f} | "
            f"OA={fused_val_result.oa:.4f} | AA={fused_val_result.aa:.4f} | "
            f"Kappa={fused_val_result.kappa:.4f}"
        )
        print(
            f"[TRAIN-ONLY 3-SCALE CRF] strength={float(crf_cfg['strength']):.2f} | "
            f"gate={float(crf_cfg['confidence_gate']):.2f} | "
            f"OA={refined_val_result.oa:.4f} | AA={refined_val_result.aa:.4f} | "
            f"Kappa={refined_val_result.kappa:.4f}"
        )
        selection_record = {
            "run_id": int(run_id),
            "selection_seed": int(selection_seed),
            "selection_group_size": int(args.selection_group_size),
            "selection_train_count": int((selection_train > 0).sum()),
            "selection_val_count": int((selection_val > 0).sum()),
            "selected_profile": selected_name,
            "selected_epoch": int(selected_epoch),
            "specialist_epoch": int(specialist_epoch),
            "weak_class_ids_zero_based": list(weak_ids),
            "weak_class_names": [CLASS_NAMES[i] for i in weak_ids],
            "specialist_focus_boost": float(specialist_args.focus_boost),
            "two_expert_fusion": dict(fusion_cfg),
            "multiscale_crf": dict(crf_cfg),
            "fused_val_oa": float(fused_val_result.oa),
            "fused_val_aa": float(fused_val_result.aa),
            "fused_val_kappa": float(fused_val_result.kappa),
            "refined_val_oa": float(refined_val_result.oa),
            "refined_val_aa": float(refined_val_result.aa),
            "refined_val_kappa": float(refined_val_result.kappa),
            "selected_profile_values": selected_profile["values"],
            "best_smoothed_score": float(selected_artifacts.best_score),
            "best_val_oa": float(selected_artifacts.best_val.oa),
            "best_val_aa": float(selected_artifacts.best_val.aa),
            "best_val_kappa": float(selected_artifacts.best_val.kappa),
            "selection_metric": str(args.selection_metric),
            "selection_smooth": int(args.selection_smooth),
            "profiles": [
                {
                    "name": str(item["name"]),
                    "values": item["values"],
                    "best_epoch": int(item["artifacts"].best_epoch),
                    "best_val_oa": float(item["artifacts"].best_val.oa),
                    "best_val_aa": float(item["artifacts"].best_val.aa),
                    "best_val_kappa": float(item["artifacts"].best_val.kappa),
                    "bottom_mean": float(item["bottom_mean"]),
                    "robust_score": float(item["robust_score"]),
                    "history": item["artifacts"].history,
                }
                for item in profile_runs
            ],
        }
        os.makedirs(args.output_dir, exist_ok=True)
        selection_path = os.path.join(args.output_dir, f"selection_run_{run_id:02d}.json")
        with open(selection_path, "w", encoding="utf-8") as handle:
            json.dump(selection_record, handle, ensure_ascii=False, indent=2)
        print(
            f"[STAGE A SELECTED] profile={selected_name} | epoch={selected_epoch} | "
            f"val_OA={selected_artifacts.best_val.oa:.4f} | "
            f"val_AA={selected_artifacts.best_val.aa:.4f} | "
            f"val_Kappa={selected_artifacts.best_val.kappa:.4f}"
        )
        del (
            selection_train,
            selection_val,
            selection_prepared,
            profile_runs,
            selection_val_ds,
            selection_val_loader,
            global_val_logits,
            specialist_val_logits,
            fused_val_scores,
            refined_val_scores,
            val_features,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        apply_training_profile(args, args.fixed_training_profile)
        selected_epoch = int(args.final_epochs)
        specialist_epoch = int(args.final_epochs)

    print("\n" + "=" * 80)
    print("[STAGE B] Full training on houston_train only")
    print(
        f"[INFO] selected profile={args.active_training_profile}; "
        f"global epochs={selected_epoch}; specialist epochs={specialist_epoch}; "
        "two identically structured CDR-GWNet experts"
    )
    print("[INFO] houston_test is not accessed during preprocessing or training")

    full_train_mask = tr_label.copy()
    empty_val = np.zeros_like(tr_label, dtype=np.int64)
    if prepared is None:
        prepared = prepare_scene(hsi, lidar, full_train_mask, args.pca_dim, args.patch_size)
    cache_mb = prepared.cache.padded_nbytes / (1024.0 ** 2)
    print(f"[INFO] full-train PCA dims={prepared.pca_model.n_components_}; shared padded cache={cache_mb:.1f} MiB")

    model_builder = make_builder(
        args,
        int(prepared.cache.hsi_pad.shape[-1]),
        int(prepared.cache.pca_pad.shape[-1]),
        num_classes,
    )
    final_seed = base_seed + 1000
    print("\n" + "-" * 80)
    print(f"[GLOBAL EXPERT] seed={final_seed} | epochs={selected_epoch}")
    global_artifacts = fit_split(
        args=args,
        hsi=hsi,
        lidar=lidar,
        train_mask=full_train_mask,
        val_mask=empty_val,
        num_classes=num_classes,
        device=device,
        seed=final_seed,
        epochs=selected_epoch,
        save_checkpoint=True,
        prepared=prepared,
        scheduler_total_epochs=args.selection_epochs if args.select_epochs else selected_epoch,
    )
    if global_artifacts.checkpoint_state is None:
        raise RuntimeError("Global-expert training did not return its final checkpoint.")
    global_state = global_artifacts.checkpoint_state

    specialist_args = copy.deepcopy(args)
    specialist_args.focus_boost = max(float(args.specialist_focus_boost), float(args.focus_boost))
    specialist_seed = base_seed + 2000
    print("\n" + "-" * 80)
    print(
        f"[WEAK-CLASS EXPERT] seed={specialist_seed} | epochs={specialist_epoch} | "
        f"focus={','.join(str(i + 1) for i in weak_ids)} | "
        f"focus_boost={specialist_args.focus_boost:.3f}"
    )
    specialist_artifacts = fit_split(
        args=specialist_args,
        hsi=hsi,
        lidar=lidar,
        train_mask=full_train_mask,
        val_mask=empty_val,
        num_classes=num_classes,
        device=device,
        seed=specialist_seed,
        epochs=specialist_epoch,
        save_checkpoint=True,
        prepared=prepared,
        scheduler_total_epochs=args.selection_epochs if args.select_epochs else specialist_epoch,
        focus_ids=weak_ids,
    )
    if specialist_artifacts.checkpoint_state is None:
        raise RuntimeError("Weak-class-expert training did not return its final checkpoint.")
    specialist_state = specialist_artifacts.checkpoint_state
    print("[INFO] exactly two final EMA checkpoints; no snapshot ensemble and no TTA")

    print("\n" + "=" * 80)
    print("[STAGE C] houston_test inference with two CDR-GWNet checkpoints")
    test_coords, test_labels = mask_to_coords_labels(ts_label)
    test_ds = HoustonPatchDataset(
        prepared.hsi_norm, prepared.pca_hsi, prepared.lidar_norm,
        test_coords, test_labels, args.patch_size, augment=False, cache=prepared.cache,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **_loader_kwargs(args.resolved_num_workers, args.pin_memory, args.persistent_workers, args.prefetch_factor),
    )
    global_test_logits, test_labels_from_loader = infer_single_state_logits(
        global_state,
        model_builder,
        test_loader,
        device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    specialist_test_logits, specialist_test_labels = infer_single_state_logits(
        specialist_state,
        model_builder,
        test_loader,
        device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    if not np.array_equal(test_labels_from_loader, specialist_test_labels):
        raise RuntimeError("Final expert label orders differ.")
    global_test_res = compute_metrics(
        test_labels_from_loader,
        global_test_logits.argmax(axis=1),
        num_classes,
    )
    fused_test_scores = fuse_two_expert_probabilities(
        global_test_logits,
        specialist_test_logits,
        weak_ids,
        fusion_cfg["base_weight"],
        fusion_cfg["weak_weight"],
    )
    del global_test_logits, specialist_test_logits
    full_train_coords, _ = mask_to_coords_labels(full_train_mask)
    _, full_feature_mean, full_feature_std = _scene_center_features(
        prepared,
        full_train_coords,
        args.crf_pca_dims,
    )
    test_features, _, _ = _scene_center_features(
        prepared,
        test_coords,
        args.crf_pca_dims,
        feature_mean=full_feature_mean,
        feature_std=full_feature_std,
    )
    refined_test_scores = multiscale_crf_refine(
        fused_test_scores,
        test_coords,
        test_features,
        gt.shape,
        weak_ids,
        strength=float(crf_cfg["strength"]),
        confidence_gate=float(crf_cfg["confidence_gate"]),
        steps=int(crf_cfg["steps"]),
        radii=[int(v) for v in crf_cfg["radii"]],
        sigma_hsi=args.crf_sigma_hsi,
        sigma_lidar=args.crf_sigma_lidar,
        sigma_spatial=args.crf_sigma_spatial,
    )
    test_res = compute_metrics(
        test_labels_from_loader,
        refined_test_scores.argmax(axis=1),
        num_classes,
    )
    print(
        f"[RUN {run_id} GLOBAL-ONLY] OA={global_test_res.oa:.4f} | "
        f"AA={global_test_res.aa:.4f} | Kappa={global_test_res.kappa:.4f}"
    )
    print(f"[RUN {run_id} TEST] OA={test_res.oa:.4f} | AA={test_res.aa:.4f} | Kappa={test_res.kappa:.4f}")
    print(
        f"[RUN {run_id} GAIN VS GLOBAL] dOA={100.0 * (test_res.oa - global_test_res.oa):+.3f} pp | "
        f"dAA={100.0 * (test_res.aa - global_test_res.aa):+.3f} pp | "
        f"dKappa={100.0 * (test_res.kappa - global_test_res.kappa):+.3f} pp"
    )
    print(
        f"[RUN {run_id} TEST] transport={class_group_mean(test_res.per_class_acc, FOCUS_IDS):.4f} | "
        f"urban={class_group_mean(test_res.per_class_acc, URBAN_IDS):.4f}"
    )
    print("[TEST] Per-class accuracy")
    for cls_idx in range(num_classes):
        print(f"  {cls_idx + 1:02d}. {CLASS_NAMES[cls_idx]:<18s} : {test_res.per_class_acc[cls_idx]:.4f}")

    test_pred = test_res.y_pred.astype(np.int64)
    del fused_test_scores, refined_test_scores, test_features
    run_dir = os.path.join(args.output_dir, f"run_{run_id:02d}")
    paths: Dict[str, str] = {}
    if args.save_artifacts:
        print("\n" + "=" * 80)
        print(f"[STAGE D] Saving run {run_id} official artifacts")
        os.makedirs(run_dir, exist_ok=True)
        global_state_path = os.path.join(run_dir, "global_expert_ema_state.pt")
        specialist_state_path = os.path.join(run_dir, "weak_class_expert_ema_state.pt")
        torch.save(global_state, global_state_path)
        torch.save(specialist_state, specialist_state_path)
        paths["global_model_state"] = global_state_path
        paths["specialist_model_state"] = specialist_state_path
        fusion_path = os.path.join(run_dir, "train_only_fusion_configuration.json")
        with open(fusion_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "weak_class_ids_zero_based": list(weak_ids),
                    "weak_class_names": [CLASS_NAMES[i] for i in weak_ids],
                    "two_expert_fusion": dict(fusion_cfg),
                    "multiscale_crf": dict(crf_cfg),
                    "crf_sigmas": {
                        "hsi": float(args.crf_sigma_hsi),
                        "lidar": float(args.crf_sigma_lidar),
                        "spatial": float(args.crf_sigma_spatial),
                    },
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        paths["fusion_configuration"] = fusion_path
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
                batch_size=args.eval_batch_size,
                shuffle=False,
                drop_last=False,
                **_loader_kwargs(args.resolved_num_workers, args.pin_memory, args.persistent_workers, args.prefetch_factor),
            )
            global_full_logits, full_labels_from_loader = infer_single_state_logits(
                global_state,
                model_builder,
                full_loader,
                device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            specialist_full_logits, specialist_full_labels = infer_single_state_logits(
                specialist_state,
                model_builder,
                full_loader,
                device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            if not np.array_equal(full_labels_from_loader, specialist_full_labels):
                raise RuntimeError("All-label expert prediction orders differ.")
            full_scores = fuse_two_expert_probabilities(
                global_full_logits,
                specialist_full_logits,
                weak_ids,
                fusion_cfg["base_weight"],
                fusion_cfg["weak_weight"],
            )
            del global_full_logits, specialist_full_logits
            full_features, _, _ = _scene_center_features(
                prepared,
                full_coords,
                args.crf_pca_dims,
                feature_mean=full_feature_mean,
                feature_std=full_feature_std,
            )
            full_scores = multiscale_crf_refine(
                full_scores,
                full_coords,
                full_features,
                gt.shape,
                weak_ids,
                strength=float(crf_cfg["strength"]),
                confidence_gate=float(crf_cfg["confidence_gate"]),
                steps=int(crf_cfg["steps"]),
                radii=[int(v) for v in crf_cfg["radii"]],
                sigma_hsi=args.crf_sigma_hsi,
                sigma_lidar=args.crf_sigma_lidar,
                sigma_spatial=args.crf_sigma_spatial,
            )
            full_pred = full_scores.argmax(axis=1).astype(np.int64)
            paths.update(save_all_labeled_artifacts(
                run_dir=run_dir, gt=gt, full_coords=full_coords,
                full_pred=full_pred, run_id=run_id, dpi=args.artifact_dpi,
            ))
            print(f"[SAVED] All-labeled map artifacts -> {os.path.abspath(run_dir)}")
        else:
            print("[INFO] Skipped all-labeled map inference. Use --predict-all-labeled to enable it.")
    else:
        print("[INFO] Artifact saving disabled by --no-save-artifacts")

    return {
        "seed": int(base_seed),
        "oa": test_res.oa,
        "aa": test_res.aa,
        "kappa": test_res.kappa,
        "transportation_group": class_group_mean(test_res.per_class_acc, FOCUS_IDS),
        "urban_group": class_group_mean(test_res.per_class_acc, URBAN_IDS),
        "per_class": test_res.per_class_acc.copy(),
        "run_dir": run_dir,
        "paths": paths,
        "selected_epoch": selected_epoch,
        "specialist_epoch": specialist_epoch,
        "weak_class_ids": list(weak_ids),
        "fusion_configuration": {**fusion_cfg, "crf": dict(crf_cfg)},
        "global_only_oa": global_test_res.oa,
        "global_only_aa": global_test_res.aa,
        "global_only_kappa": global_test_res.kappa,
        "y_pred": test_pred.copy(),
    }


def inspect_learned_controls(
    state: Dict[str, torch.Tensor],
    model_builder,
    final_epoch: int,
) -> Tuple[Dict[str, float], Dict[str, float]]:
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


def run_bounded_single_protocol(
    args,
    data: Dict[str, np.ndarray],
    device: torch.device,
    run_id: int,
    base_seed: int,
    prepared: Optional[PreparedScene] = None,
) -> Dict:
    """Formal Houston 2018 protocol: one full-train EMA checkpoint per run."""
    hsi, lidar = data["hsi"], data["lidar"]
    tr_label, ts_label, gt = data["tr"], data["ts"], data["gt"]
    num_classes = len(CLASS_NAMES)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_amp = bool(args.amp and device.type == "cuda")

    print("\n" + "#" * 88)
    print(f"[GLOBAL RUN {run_id}/{args.runs}] seed={base_seed}")
    if args.diagnostic_cv:
        maybe_run_diagnostic_cv(args, data, device, base_seed)

    if prepared is None:
        prepared = prepare_scene(hsi, lidar, tr_label, args.pca_dim, args.patch_size)
    empty_val = np.zeros_like(tr_label, dtype=np.int64)
    print(
        "[STAGE A] Training one CDR-GWNet EMA model | "
        f"variant={getattr(args, 'ablation_variant', 'full')}"
    )
    print(f"[INFO] epochs={args.final_epochs}; no expert/CRF/ensemble/TTA")
    artifacts = fit_split(
        args=args,
        hsi=hsi,
        lidar=lidar,
        train_mask=tr_label,
        val_mask=empty_val,
        num_classes=num_classes,
        device=device,
        seed=base_seed,
        epochs=args.final_epochs,
        save_checkpoint=True,
        prepared=prepared,
        scheduler_total_epochs=args.final_epochs,
        focus_ids=FOCUS_IDS,
    )
    state = artifacts.checkpoint_state
    if state is None:
        raise RuntimeError("The single-model training stage did not produce an EMA checkpoint.")

    test_coords, test_labels = mask_to_coords_labels(ts_label)
    test_ds = HoustonPatchDataset(
        prepared.hsi_norm,
        prepared.pca_hsi,
        prepared.lidar_norm,
        test_coords,
        test_labels,
        args.patch_size,
        augment=False,
        cache=prepared.cache,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **_loader_kwargs(
            args.resolved_num_workers,
            args.pin_memory,
            args.persistent_workers,
            args.prefetch_factor,
        ),
    )
    model_builder = make_builder(
        args,
        int(prepared.cache.hsi_pad.shape[-1]),
        int(prepared.cache.pca_pad.shape[-1]),
        num_classes,
    )
    learned_gates, learned_strengths = inspect_learned_controls(
        state, model_builder, args.final_epochs
    )
    print(f"[LEARNED GLOBAL GATES] {learned_gates}")
    print(f"[EFFECTIVE BRANCH STRENGTHS] {learned_strengths}")

    print("[STAGE B] Official houston_test inference with the single EMA checkpoint")
    test_logits, labels = infer_single_state_logits(
        state,
        model_builder,
        test_loader,
        device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    test_pred = test_logits.argmax(axis=1).astype(np.int64)
    test_res = compute_metrics(labels, test_pred, num_classes)
    print(
        f"[RUN {run_id} TEST] OA={test_res.oa:.4f} | "
        f"AA={test_res.aa:.4f} | Kappa={test_res.kappa:.4f}"
    )
    print(
        f"[RUN {run_id} TEST] transportation={class_group_mean(test_res.per_class_acc, FOCUS_IDS):.4f} | "
        f"urban={class_group_mean(test_res.per_class_acc, URBAN_IDS):.4f}"
    )
    for cls_idx, acc in enumerate(test_res.per_class_acc):
        print(f"  {cls_idx + 1:02d}. {CLASS_NAMES[cls_idx]:<26s}: {acc:.4f}")

    run_dir = os.path.join(args.output_dir, f"run_{run_id:02d}")
    paths: Dict[str, str] = {}
    if args.save_artifacts:
        os.makedirs(run_dir, exist_ok=True)
        checkpoint_path = os.path.join(run_dir, "final_ema_state.pt")
        torch.save(state, checkpoint_path)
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
            full_coords, full_labels = mask_to_coords_labels(gt)
            full_ds = HoustonPatchDataset(
                prepared.hsi_norm,
                prepared.pca_hsi,
                prepared.lidar_norm,
                full_coords,
                full_labels,
                args.patch_size,
                augment=False,
                cache=prepared.cache,
            )
            full_loader = DataLoader(
                full_ds,
                batch_size=args.eval_batch_size,
                shuffle=False,
                drop_last=False,
                **_loader_kwargs(
                    args.resolved_num_workers,
                    args.pin_memory,
                    args.persistent_workers,
                    args.prefetch_factor,
                ),
            )
            full_logits, _ = infer_single_state_logits(
                state,
                model_builder,
                full_loader,
                device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            paths.update(save_all_labeled_artifacts(
                run_dir=run_dir,
                gt=gt,
                full_coords=full_coords,
                full_pred=full_logits.argmax(axis=1).astype(np.int64),
                run_id=run_id,
                dpi=args.artifact_dpi,
            ))
        print(f"[SAVED] Run artifacts -> {os.path.abspath(run_dir)}")

    return {
        "seed": int(base_seed),
        "oa": test_res.oa,
        "aa": test_res.aa,
        "kappa": test_res.kappa,
        "transportation_group": class_group_mean(test_res.per_class_acc, FOCUS_IDS),
        "urban_group": class_group_mean(test_res.per_class_acc, URBAN_IDS),
        "per_class": test_res.per_class_acc.copy(),
        "run_dir": run_dir,
        "paths": paths,
        "selected_epoch": int(args.final_epochs),
        "component_gates": learned_gates,
        "component_strengths": learned_strengths,
    }


def _run_self_test() -> None:
    """CPU forward/backward smoke test for every declared ablation path."""
    torch.set_num_threads(1)
    parameter_counts: Dict[str, int] = {}
    for name in ABLATION_ORDER:
        config = ABLATION_CONFIGS[name]
        model = SlimWaveletHoustonNet(
            hsi_channels=48, pca_channels=30, num_classes=20,
            patch_size=13, base_ch=32, lidar_ch=24, graph_ch=36, urban_ch=28,
            dropout=0.16, drop_path=0.03,
            gsd_m=0.5, wavelet_supports_m=[1.0, 2.0, 4.0, 6.0], strip_k=5,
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
            bounded_residual=config["bounded_residual"],
            ablation="no_center",
        )
        raw = torch.randn(2, 48, 13, 13)
        pca = torch.randn(2, 30, 13, 13)
        lidar = torch.randn(2, 1, 13, 13)
        logits, urban_logits, aux = model(raw, pca, lidar, return_aux=True)
        loss = logits.square().mean()
        if config["urban_enabled"]:
            loss = loss + urban_logits.square().mean()
        if config["cdr_enabled"]:
            loss = loss + cross_modal_discrepancy_regularizer(
                aux, torch.tensor([0, 1])
            )
        loss.backward()
        parameter_counts[name] = sum(
            parameter.numel() for parameter in model.parameters()
        )
        strengths = {
            key: float(value.detach()) for key, value in model.component_strengths().items()
        }
        print(
            f"[SELF-TEST PASS] {name:<20s} logits={tuple(logits.shape)} "
            f"urban={tuple(urban_logits.shape)} params={parameter_counts[name]} "
            f"strengths={strengths}"
        )
    if len(set(parameter_counts.values())) != 1:
        raise RuntimeError(f"Ablation parameter counts differ: {parameter_counts}")


def validate_ablation_models(
    base_args,
    variants: Sequence[str],
    raw_channels: int,
    pca_channels: int,
) -> Dict[str, int]:
    """Construct and forward every active variant before long training starts."""
    parameter_counts: Dict[str, int] = {}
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
            "bounded_residual": bool(config["bounded_residual"]),
        }
        observed_flags = {
            key: bool(getattr(model, key)) for key in expected_flags
        }
        if observed_flags != expected_flags:
            raise RuntimeError(
                f"{name}: ablation flags were not propagated: "
                f"expected={expected_flags}, observed={observed_flags}"
            )
        if not isinstance(model.hsi_stem, PlainHSIStem):
            raise RuntimeError(f"{name}: no-center HSI trunk was not preserved.")
        parameter_counts[name] = sum(
            parameter.numel() for parameter in model.parameters()
        )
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
            raise RuntimeError(
                f"{name}: invalid urban logits shape {tuple(urban_logits.shape)}"
            )
        if "heterogeneity_index" not in aux:
            raise RuntimeError(f"{name}: incomplete CDR auxiliary contract.")
        strengths = {
            key: float(value.detach())
            for key, value in model.component_strengths().items()
        }
        enabled_by_component = {
            "cdr": expected_flags["cdr_enabled"],
            "wavelet": expected_flags["wavelet_enabled"],
            "strip": expected_flags["strip_enabled"],
            "urban": expected_flags["urban_enabled"],
        }
        for component, enabled in enabled_by_component.items():
            strength = strengths[component]
            if enabled and not (strength > 0.0):
                raise RuntimeError(
                    f"{name}: enabled {component} strength is not positive."
                )
            if not enabled and abs(strength) > 1e-12:
                raise RuntimeError(
                    f"{name}: disabled {component} strength is not zero."
                )
        del model, logits, urban_logits, aux
    if len(set(parameter_counts.values())) != 1:
        raise RuntimeError(
            "Capacity-control failure: variants have different total parameter "
            f"counts: {parameter_counts}"
        )
    print(
        "[CHECK PASS] all requested ablations construct/forward correctly; "
        f"total parameters={next(iter(parameter_counts.values())):,}"
    )
    return parameter_counts


def _validate_startup_model(args) -> None:
    """Backward-compatible one-variant startup check."""
    variant = getattr(args, "ablation_variant", "full")
    validate_ablation_models(
        args,
        [variant],
        raw_channels=48,
        pca_channels=args.pca_dim,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        "Global-gated adaptive CDR-GWNet ablation for Houston 2018"
    )
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(ABLATION_ORDER),
        help=(
            "Comma-separated subset of: full,no_cdr,no_wavelet,no_strip,"
            "no_urban,unbounded_residual"
        ),
    )
    parser.add_argument(
        "--protocol", choices=["provided", "canonical_1m"], default="provided",
        help="provided uses houston_train/houston_test exactly; canonical_1m keeps one odd/odd pixel per original 1 m cell.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run a synthetic forward/backward smoke test without .mat inputs.")
    parser.add_argument(
        "--save-artifacts",
        dest="save_artifacts",
        action="store_true",
        default=False,
        help="Save per-run checkpoints/maps; disabled by default for the 18-job ablation.",
    )
    parser.add_argument("--no-save-artifacts", dest="save_artifacts", action="store_false")
    parser.add_argument("--predict-all-labeled", dest="predict_all_labeled", action="store_true", default=False)
    parser.add_argument("--skip-all-labeled-map", dest="predict_all_labeled", action="store_false")
    parser.add_argument("--artifact-dpi", type=int, default=300)
    parser.add_argument("--runs", type=int, default=3, help="Fixed three-run reporting protocol.")
    parser.add_argument("--patch-size", type=int, default=13)
    parser.add_argument("--pca-dim", type=int, default=30)
    parser.add_argument("--final-epochs", type=int, default=120, help="Fallback epoch count when --fixed-epochs is used.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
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
    parser.add_argument("--ema-decay", type=float, default=0.997)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--focus-boost", type=float, default=0.00)
    parser.add_argument("--urban-aux-w", type=float, default=0.04)
    parser.add_argument("--class-weight-power", type=float, default=0.50)
    parser.add_argument("--urban-class-weight-power", type=float, default=0.35)
    parser.add_argument("--class-weight-max-ratio", type=float, default=3.0)
    loss_norm_group = parser.add_mutually_exclusive_group()
    loss_norm_group.add_argument("--normalize-weighted-loss", dest="normalize_weighted_loss", action="store_true")
    loss_norm_group.add_argument("--legacy-weighted-mean", dest="normalize_weighted_loss", action="store_false")
    parser.set_defaults(normalize_weighted_loss=True)
    parser.add_argument("--gsd-m", type=float, default=0.5)
    parser.add_argument("--wavelet-supports-m", type=str, default="1,2,4,6")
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
    parser.add_argument("--hsi-noise-std", type=float, default=0.004)
    parser.add_argument("--lidar-noise-std", type=float, default=0.004)
    parser.add_argument("--hsi-noise-prob", type=float, default=0.35)
    parser.add_argument("--lidar-noise-prob", type=float, default=0.20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", default=True)
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--allow-tf32", action="store_true", help="Optional CUDA throughput setting; changes float32 numerical paths, so validate parity before reporting.")
    parser.add_argument("--diagnostic-cv", action="store_true")
    parser.add_argument("--cv-val-ratio", type=float, default=0.20)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--cv-epochs", type=int, default=90)
    parser.add_argument("--block-size", type=int, default=45)
    args = parser.parse_args()

    variants = parse_ablation_variants(args.variants)
    args.ablation = "no_center"
    args.ablation_variant = "full"
    args.cdr_enabled = True
    args.wavelet_enabled = True
    args.strip_enabled = True
    args.urban_enabled = True
    args.bounded_residual = True
    # Internal defaults used only by the optional diagnostic validation helper.
    args.selection_metric = "oa_kappa"
    args.selection_smooth = 3
    args.min_final_epochs = min(60, args.final_epochs)

    if args.self_test:
        _run_self_test()
        return
    if args.final_epochs <= 0:
        raise ValueError("--final-epochs must be positive.")
    if args.runs != 3:
        raise ValueError("--runs must be 3 for the fixed three-run reporting protocol.")
    if args.warmup_epochs < 0 or args.regularizer_warmup < 0:
        raise ValueError("Warm-up epoch counts cannot be negative.")
    if args.branch_warmup_epochs < 0 or args.branch_ramp_epochs <= 0:
        raise ValueError("Branch warm-up must be non-negative and ramp must be positive.")
    if not (0.0 <= args.hsi_noise_prob <= 1.0 and 0.0 <= args.lidar_noise_prob <= 1.0):
        raise ValueError("Noise probabilities must be in [0, 1].")
    if args.hsi_noise_std < 0.0 or args.lidar_noise_std < 0.0:
        raise ValueError("Noise standard deviations cannot be negative.")
    if args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("--batch-size and --eval-batch-size must both be positive.")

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

    parameter_counts = validate_ablation_models(
        args,
        variants,
        raw_channels=48,
        pca_channels=args.pca_dim,
    )

    data = load_houston_2018(args.data_root, protocol=args.protocol)
    hsi, lidar, tr_label, ts_label = data["hsi"], data["lidar"], data["tr"], data["ts"]
    output_root = os.path.abspath(args.output_dir)
    os.makedirs(output_root, exist_ok=True)

    print(f"[INFO] data-root={args.data_root}")
    print(f"[INFO] output-dir={output_root}")
    print(f"[INFO] HSI shape={hsi.shape}, LiDAR shape={lidar.shape}")
    print(f"[INFO] total train labels={int((tr_label > 0).sum())}, total test labels={int((ts_label > 0).sum())}")
    print(f"[INFO] evaluation protocol={data['protocol']}")
    print(f"[INFO] device={device}; AMP={bool(args.amp and device.type == 'cuda')} ({args.amp_dtype}); TF32={bool(args.allow_tf32 and device.type == 'cuda')}")
    if device.type == "cuda":
        gpu_props = torch.cuda.get_device_properties(device)
        print(f"[INFO] GPU={gpu_props.name}; memory={gpu_props.total_memory / (1024 ** 3):.2f} GiB")
    print(f"[INFO] loader: workers={args.resolved_num_workers}, pin_memory={args.pin_memory}, persistent_workers={args.persistent_workers}, prefetch_factor={args.prefetch_factor}")
    print(f"[INFO] variants={variants}")
    print(
        f"[INFO] training jobs={len(variants)} variants × {args.runs} matched seeds "
        f"= {len(variants) * args.runs}"
    )
    print("[INFO] formal trunk is fixed to the MUUFL-compatible no-center architecture for every variant.")
    print("[INFO] identical preprocessing, widths, optimizer, epochs, EMA, and inference policy.")
    print("[INFO] inference policy: one final EMA model per run; no specialist, CRF, ensemble, or TTA.")
    print("[INFO] per-run maps/checkpoints are disabled by default; use --save-artifacts only if needed.")
    print("[INFO] protocol invariant: houston_train only for fitted preprocessing/training; houston_test only for final evaluation/maps.")
    if data["protocol"] == "provided":
        print(
            "[PROTOCOL NOTE] The supplied zero-based split is reproduced exactly. Because the distributed "
            "0.5 m label raster repeats many original 1 m cells, use --protocol canonical_1m for the "
            "one-center-per-cell sensitivity experiment."
        )

    print("[INFO] fitting train-only standardization/PCA and building the shared scene cache...")
    prepared = prepare_scene(hsi, lidar, tr_label, args.pca_dim, args.patch_size)
    print(
        f"[INFO] PCA dims={prepared.pca_model.n_components_}; "
        f"persistent scene cache={prepared.cache.padded_nbytes / (1024.0 ** 3):.2f} GiB"
    )

    all_results: Dict[str, List[Dict]] = {}
    for variant_index, variant in enumerate(variants, start=1):
        variant_args = configure_factor_ablation(args, variant)
        variant_args.output_dir = os.path.join(output_root, variant)
        os.makedirs(variant_args.output_dir, exist_ok=True)
        write_experiment_manifest(variant_args, data, variant_args.output_dir)
        config = ABLATION_CONFIGS[variant]
        print("\n" + "=" * 88)
        print(
            f"[VARIANT {variant_index}/{len(variants)}] "
            f"{variant}: {config['label']}"
        )
        print(f"[DISABLED/CHANGED] {config['disabled_factor']}")
        print(
            "[ACTIVE] "
            f"CDR={variant_args.cdr_enabled}, "
            f"wavelet={variant_args.wavelet_enabled}, "
            f"strip={variant_args.strip_enabled}, "
            f"urban={variant_args.urban_enabled}, "
            f"bounded={variant_args.bounded_residual}"
        )
        variant_results: List[Dict] = []
        for run_id in range(1, variant_args.runs + 1):
            base_seed = variant_args.seed + (run_id - 1)
            set_seed(base_seed)
            variant_results.append(
                run_bounded_single_protocol(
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
            f"Kappa={summary['kappa'].mean():.4f} ± "
            f"{summary['kappa'].std(ddof=ddof):.4f}"
        )

    rows = save_ablation_comparison(
        all_results,
        parameter_counts,
        os.path.join(output_root, "comparison"),
        protocol=data["protocol"],
    )
    print("\n" + "#" * 88)
    print("Final ablation comparison (mean ± sample std)")
    for row in rows:
        drop = row["OA_drop_vs_full"]
        drop_text = "n/a" if drop is None else f"{float(drop):.4f}"
        print(
            f"{row['variant']:<20s} | "
            f"OA={float(row['OA_mean']):.4f} ± {float(row['OA_std']):.4f} | "
            f"AA={float(row['AA_mean']):.4f} ± {float(row['AA_std']):.4f} | "
            f"Kappa={float(row['Kappa_mean']):.4f} ± "
            f"{float(row['Kappa_std']):.4f} | OA drop={drop_text}"
        )
    print(
        f"[SAVED] Comparison tables -> "
        f"{os.path.join(output_root, 'comparison')}"
    )


if __name__ == "__main__":
    main()
