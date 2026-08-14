"""Global-gated adaptive CDR-GWNet ablation for the MUUFL Gulfport data set.

Six configurations test five claimed factors while preserving the selected
no-center trunk, tensor widths, total parameter allocation, cached split,
train-only preprocessing, optimizer, EMA policy, and matched seeds:

1. full: complete global-gated adaptive CDR-GWNet;
2. no_cdr: disable the discrepancy residual and its regularizer;
3. no_wavelet: disable only the metric graph-wavelet residual;
4. no_strip: disable only the orientation-adaptive strip residual;
5. no_urban: disable the urban auxiliary loss and mass-preserving fusion;
6. unbounded_residual: retain the same initial amplitudes and scalar parameter
   count but replace bounded CDR/wavelet/strip amplitudes with softplus values.

Every residual branch has one dataset-level hard gate and a one-sided RMS
controller that can attenuate a correction but never amplify it. The urban
conditional mixture stays bounded so it remains a valid convex distribution.

An optional ``full_repeat`` configuration is identical to ``full`` and exists
only to diagnose numerical reproducibility. Every requested configuration uses
the same three canonical 100-sample-per-class splits and the same train-only
multi-fold epoch-selection procedure. Test labels are used only after the final
EMA model for a run has been trained.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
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
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = Path(r"E:\pythonproject7\MUUFLGulfport-master\MUUFLGulfport-master")
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "muufl_globalgate_cdr_gwnet_ablation_runs"
DEFAULT_SPLIT_DIR = SCRIPT_DIR / "MUUFL_CDR_protocol_splits"

CLASS_NAMES = (
    "Trees",
    "Mostly grass",
    "Mixed ground surface",
    "Dirt and sand",
    "Road",
    "Water",
    "Building shadow",
    "Building",
    "Sidewalk",
    "Yellow curb",
    "Cloth panels",
)

# Zero-based semantic groups fixed before test evaluation.  These replace only
# the Houston class IDs; the dual-head design and forward path are unchanged.
URBAN_IDS = (4, 6, 7, 8, 9, 10)
FOCUS_IDS = (4, 8, 9)

ABLATION_ORDER = (
    "full",
    "no_cdr",
    "no_wavelet",
    "no_strip",
    "no_urban",
    "unbounded_residual",
)
DIAGNOSTIC_VARIANTS = ("full_repeat",)
ABLATION_CONFIGS = {
    "full": {
        "label": "Full global-gated adaptive CDR-GWNet",
        "changed_factor": "None",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": True,
    },
    "no_cdr": {
        "label": "w/o CDR correction",
        "changed_factor": "Cross-modal discrepancy residual + regularizer",
        "cdr_enabled": False,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": True,
    },
    "no_wavelet": {
        "label": "w/o graph-wavelet residual",
        "changed_factor": "Metric graph-wavelet residual",
        "cdr_enabled": True,
        "wavelet_enabled": False,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": True,
    },
    "no_strip": {
        "label": "w/o orientation-strip residual",
        "changed_factor": "Orientation-adaptive strip residual",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": False,
        "urban_enabled": True,
        "bounded_residual": True,
    },
    "no_urban": {
        "label": "w/o urban conditional branch",
        "changed_factor": "Urban auxiliary loss + mass-preserving conditional fusion",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": False,
        "bounded_residual": True,
    },
    "unbounded_residual": {
        "label": "Positive unbounded residual amplitudes",
        "changed_factor": "Sigmoid upper bound on CDR/wavelet/strip amplitudes",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": False,
    },
    "full_repeat": {
        "label": "Exact full-model repeat",
        "changed_factor": "None; numerical reproducibility diagnostic only",
        "cdr_enabled": True,
        "wavelet_enabled": True,
        "strip_enabled": True,
        "urban_enabled": True,
        "bounded_residual": True,
    },
}


def configure_ablation(args, variant: str):
    if variant not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown variant '{variant}'")
    config = ABLATION_CONFIGS[variant]
    out = copy.deepcopy(args)
    out.ablation_variant = variant
    out.cdr_enabled = bool(config["cdr_enabled"])
    out.wavelet_enabled = bool(config["wavelet_enabled"])
    out.strip_enabled = bool(config["strip_enabled"])
    out.urban_enabled = bool(config["urban_enabled"])
    out.bounded_residual = bool(config["bounded_residual"])
    out.hetero_loss_w = float(args.hetero_loss_w) if out.cdr_enabled else 0.0
    out.urban_aux_w = float(args.urban_aux_w) if out.urban_enabled else 0.0
    return out


def parse_variants(value: str) -> List[str]:
    requested = [item.strip().lower() for item in str(value).split(",") if item.strip()]
    if not requested:
        return list(ABLATION_ORDER)
    unknown = [item for item in requested if item not in ABLATION_CONFIGS]
    if unknown:
        raise ValueError(
            f"Unknown variants {unknown}; choices={list(ABLATION_ORDER + DIAGNOSTIC_VARIANTS)}"
        )
    return list(dict.fromkeys(requested))

CLASS_COLORS = np.asarray(
    [
        [0.00, 0.50, 0.00],
        [0.50, 0.80, 0.25],
        [0.55, 0.40, 0.20],
        [0.85, 0.70, 0.35],
        [0.45, 0.45, 0.45],
        [0.10, 0.35, 0.90],
        [0.25, 0.20, 0.35],
        [0.85, 0.15, 0.15],
        [0.75, 0.75, 0.75],
        [1.00, 0.90, 0.05],
        [0.95, 0.30, 0.75],
    ],
    dtype=np.float32,
)


@dataclass
class Scene:
    hsi: np.ndarray
    lidar: np.ndarray
    labels: np.ndarray
    rgb: np.ndarray
    mat_path: Path


@dataclass
class Split:
    train_coords: np.ndarray
    test_coords: np.ndarray
    train_labels: np.ndarray
    test_labels: np.ndarray
    path: Path


@dataclass
class PreparedScene:
    hsi: np.ndarray
    pca: np.ndarray
    lidar: np.ndarray
    metadata: dict


@dataclass
class EvalResult:
    oa: float
    aa: float
    kappa: float
    per_class: np.ndarray
    conf_mat: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(name: str) -> torch.device:
    name = str(name).strip().lower()
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA was requested but is unavailable; using CPU.")
        name = "cpu"
    return torch.device(name)


def _find_scene_mat(data_root: str | Path) -> Path:
    root = Path(data_root).expanduser()
    if root.is_file():
        return root.resolve()
    target = "muufl_gulfport_campus_1_hsi_220_label.mat"
    direct = root / "MUUFLGulfportSceneLabels" / target
    if direct.is_file():
        return direct.resolve()
    matches = list(root.rglob(target)) if root.is_dir() else []
    if len(matches) == 1:
        return matches[0].resolve()
    if not matches:
        raise FileNotFoundError(
            f"Cannot find {target} below {root}.\n"
            f"Expected data root: {DEFAULT_DATA_ROOT}"
        )
    raise RuntimeError(f"Multiple MUUFL scene files were found: {matches}")


def _lidar_returns(value) -> list[dict]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [v for v in value.flat]
    raise TypeError(f"Unsupported hsi.Lidar representation: {type(value)!r}")


def load_muufl(data_root: str | Path) -> Scene:
    path = _find_scene_mat(data_root)
    obj = sio.loadmat(path, simplify_cells=True)
    if "hsi" not in obj:
        raise KeyError(f"Variable 'hsi' is absent from {path}")
    h = obj["hsi"]
    cube = np.asarray(h["Data"], dtype=np.float32)
    labels = np.asarray(h["sceneLabels"]["labels"], dtype=np.int16)
    rgb = np.asarray(h.get("RGB", np.zeros((*labels.shape, 3))), dtype=np.float32)
    lidar_parts = []
    for ret in _lidar_returns(h["Lidar"]):
        z = np.asarray(ret["z"], dtype=np.float32)
        if z.ndim == 2:
            z = z[..., None]
        lidar_parts.append(z)
    lidar = np.concatenate(lidar_parts, axis=-1)
    if cube.shape[:2] != labels.shape or lidar.shape[:2] != labels.shape:
        raise ValueError(f"Spatial mismatch: HSI={cube.shape}, LiDAR={lidar.shape}, labels={labels.shape}")
    present = sorted(int(v) for v in np.unique(labels) if v > 0)
    if present != list(range(1, len(CLASS_NAMES) + 1)):
        raise ValueError(f"Expected labels 1..{len(CLASS_NAMES)}, found {present}")
    print(f"[DATA] {path}")
    print(f"[DATA] HSI={cube.shape}, LiDAR={lidar.shape}, labels={labels.shape}")
    print("[DATA] labeled counts:")
    for cls in present:
        print(f"  {cls:02d}. {CLASS_NAMES[cls - 1]:22s}: {int((labels == cls).sum())}")
    return Scene(cube, lidar, labels, rgb, path)


def _label_digest(labels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest()


def get_canonical_split(
    labels: np.ndarray,
    split_dir: str | Path,
    run_id: int,
    split_seed: int,
    train_per_class: int,
) -> Split:
    split_dir = Path(split_dir).expanduser().resolve()
    split_dir.mkdir(parents=True, exist_ok=True)
    seed = int(split_seed) + int(run_id) - 1
    path = split_dir / f"cdr_split_run{run_id:02d}_seed{seed}_train{train_per_class}.npz"
    digest = _label_digest(labels)
    if path.is_file():
        z = np.load(path, allow_pickle=False)
        stored_digest = str(np.asarray(z["label_sha256"]).item())
        if stored_digest != digest:
            raise RuntimeError(f"Cached split does not match the current ground truth: {path}")
        split = Split(z["train_coords"], z["test_coords"], z["train_labels"], z["test_labels"], path)
        validate_split(labels, split, train_per_class)
        print(f"[SPLIT] loaded shared split: {path}")
        return split

    rng = np.random.default_rng(seed)
    train_coords, test_coords, train_labels, test_labels = [], [], [], []
    for cls in range(1, len(CLASS_NAMES) + 1):
        coords = np.argwhere(labels == cls).astype(np.int32)
        if len(coords) <= train_per_class:
            raise ValueError(f"Class {cls} has {len(coords)} pixels; train_per_class={train_per_class} is invalid")
        order = rng.permutation(len(coords))
        tr = coords[order[:train_per_class]]
        te = coords[order[train_per_class:]]
        train_coords.append(tr)
        test_coords.append(te)
        train_labels.append(np.full(len(tr), cls - 1, dtype=np.int64))
        test_labels.append(np.full(len(te), cls - 1, dtype=np.int64))
    split = Split(
        np.concatenate(train_coords),
        np.concatenate(test_coords),
        np.concatenate(train_labels),
        np.concatenate(test_labels),
        path,
    )
    np.savez_compressed(
        path,
        train_coords=split.train_coords,
        test_coords=split.test_coords,
        train_labels=split.train_labels,
        test_labels=split.test_labels,
        label_sha256=np.asarray(digest),
        split_seed=np.asarray(seed),
        train_per_class=np.asarray(train_per_class),
    )
    validate_split(labels, split, train_per_class)
    print(f"[SPLIT] created shared split: {path}")
    return split


def validate_split(labels: np.ndarray, split: Split, train_per_class: int) -> None:
    width = labels.shape[1]
    train_key = split.train_coords[:, 0].astype(np.int64) * width + split.train_coords[:, 1]
    test_key = split.test_coords[:, 0].astype(np.int64) * width + split.test_coords[:, 1]
    if np.intersect1d(train_key, test_key).size:
        raise RuntimeError("Training and test coordinates overlap.")
    observed = labels[split.train_coords[:, 0], split.train_coords[:, 1]].astype(np.int64) - 1
    if not np.array_equal(observed, split.train_labels):
        raise RuntimeError("Cached training labels do not match coordinates.")
    counts = np.bincount(split.train_labels, minlength=len(CLASS_NAMES))
    if not np.all(counts == train_per_class):
        raise RuntimeError(f"Invalid training counts: {counts}")


def fit_train_only(scene: Scene, split: Split, pca_dim: int) -> PreparedScene:
    rr, cc = split.train_coords[:, 0], split.train_coords[:, 1]
    hsi_train = scene.hsi[rr, cc].astype(np.float64)
    h_mu = hsi_train.mean(0)
    h_sd = hsi_train.std(0)
    h_sd[h_sd < 1e-8] = 1.0
    hsi = ((scene.hsi.astype(np.float64) - h_mu) / h_sd).astype(np.float32)
    hsi = np.nan_to_num(hsi, nan=0.0, posinf=0.0, neginf=0.0)

    n_comp = min(int(pca_dim), hsi.shape[-1], len(hsi_train) - 1)
    pca_model = PCA(n_components=n_comp, svd_solver="full", whiten=False)
    pca_model.fit(hsi[rr, cc].astype(np.float64))
    pca = pca_model.transform(hsi.reshape(-1, hsi.shape[-1]).astype(np.float64))
    pca = pca.reshape(*scene.labels.shape, n_comp).astype(np.float32)

    lidar_train = scene.lidar[rr, cc].astype(np.float64)
    l_mu = lidar_train.mean(0)
    l_sd = lidar_train.std(0)
    l_sd[l_sd < 1e-8] = 1.0
    lidar = ((scene.lidar.astype(np.float64) - l_mu) / l_sd).astype(np.float32)
    lidar = np.nan_to_num(lidar, nan=0.0, posinf=0.0, neginf=0.0)

    metadata = {
        "fit_pixels": int(len(split.train_coords)),
        "pca_components": int(n_comp),
        "pca_explained_variance_ratio_sum": float(pca_model.explained_variance_ratio_.sum()),
        "hsi_mean": h_mu.tolist(),
        "hsi_std": h_sd.tolist(),
        "lidar_mean": l_mu.tolist(),
        "lidar_std": l_sd.tolist(),
        "protocol": "Normalization and PCA fitted on canonical CDR training pixels only.",
    }
    return PreparedScene(hsi, pca, lidar, metadata)


class ScenePatchCache:
    def __init__(self, prepared: PreparedScene, patch_size: int):
        self.patch_size = int(patch_size)
        self.radius = self.patch_size // 2
        pad = ((self.radius, self.radius), (self.radius, self.radius), (0, 0))
        self.hsi = torch.from_numpy(np.pad(prepared.hsi, pad, mode="reflect").transpose(2, 0, 1))
        self.pca = torch.from_numpy(np.pad(prepared.pca, pad, mode="reflect").transpose(2, 0, 1))
        self.lidar = torch.from_numpy(np.pad(prepared.lidar, pad, mode="reflect").transpose(2, 0, 1))


class PatchDataset(Dataset):
    def __init__(
        self,
        cache: ScenePatchCache,
        coords: np.ndarray,
        labels: Optional[np.ndarray],
        return_coords: bool = False,
    ):
        self.cache = cache
        self.coords = np.asarray(coords, dtype=np.int32)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.return_coords = bool(return_coords)

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int):
        y, x = (int(v) for v in self.coords[index])
        ps = self.cache.patch_size
        raw = self.cache.hsi[:, y:y + ps, x:x + ps]
        pca = self.cache.pca[:, y:y + ps, x:x + ps]
        lidar = self.cache.lidar[:, y:y + ps, x:x + ps]
        target = -1 if self.labels is None else int(self.labels[index])
        if self.return_coords:
            return raw, pca, lidar, target, torch.tensor((y, x), dtype=torch.long)
        return raw, pca, lidar, target


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    workers: int,
    device: torch.device,
) -> DataLoader:
    kwargs: Dict[str, object] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(workers),
        "pin_memory": device.type == "cuda",
        "drop_last": False,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def stratified_inner_split(split: Split, ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if ratio <= 0.0:
        return np.arange(len(split.train_labels)), np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in range(len(CLASS_NAMES)):
        idx = np.flatnonzero(split.train_labels == cls)
        idx = idx[rng.permutation(len(idx))]
        n_val = max(1, int(round(len(idx) * ratio)))
        if len(idx) - n_val < 2:
            raise ValueError(f"Too few training pixels for class {cls + 1} after validation split")
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return np.concatenate(train_idx), np.concatenate(val_idx)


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
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


def bounded_logit(initial: float, maximum: float) -> float:
    """Return a logit whose bounded sigmoid equals ``initial``."""
    maximum = float(maximum)
    initial = float(initial)
    if maximum <= 0.0:
        raise ValueError("A residual-strength maximum must be positive")
    ratio = min(1.0 - 1e-5, max(1e-5, initial / maximum))
    return math.log(ratio / (1.0 - ratio))


def positive_unbounded_logit(initial: float) -> float:
    initial = max(float(initial), 1e-6)
    return math.log(math.expm1(initial))


def residual_parameter_init(initial: float, maximum: float, bounded: bool) -> float:
    return bounded_logit(initial, maximum) if bounded else positive_unbounded_logit(initial)


def residual_amplitude(parameter: torch.Tensor, maximum: float, bounded: bool) -> torch.Tensor:
    if bounded:
        return float(maximum) * torch.sigmoid(parameter)
    return F.softplus(parameter)


class PlainHSIStem(nn.Module):
    """Same no-center raw/PCA stem used by both selected Houston models."""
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
        return self.raw_local(self.raw_proj(raw_hsi)), self.pca_local(self.pca_proj(pca_hsi))


class PlainLiDARStem(nn.Module):
    """Houston plain LiDAR stem with a data-set-specific input channel count."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = max(8, out_ch // 2)
        self.net = nn.Sequential(
            ConvBNAct(in_ch, mid, k=3, p=1),
            ConvBNAct(mid, out_ch, k=3, p=1),
        )

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        return self.net(lidar)


class PhysicalScaleWaveletOp(nn.Module):
    """Same metric heat-kernel graph-wavelet operator as the Houston trunk."""
    def __init__(self, patch_size: int, supports_m: Sequence[float], gsd_m: float):
        super().__init__()
        if patch_size < 3 or patch_size % 2 == 0:
            raise ValueError("patch_size must be an odd integer >= 3")
        supports = np.asarray([float(v) for v in supports_m], dtype=np.float32)
        if gsd_m <= 0.0 or supports.size == 0 or np.any(supports <= 0.0):
            raise ValueError("GSD and wavelet supports must be positive")
        fov_m = float((patch_size - 1) * gsd_m)
        if float(supports.max()) > fov_m + 1e-6:
            raise ValueError(
                f"Largest support {supports.max():.3f} m exceeds the {fov_m:.3f} m patch field of view"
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
                    adjacency[i, j] = adjacency[j, i] = weight
        degree = np.diag(adjacency.sum(1) + 1e-8)
        d_inv = np.diag(1.0 / np.sqrt(np.diag(degree)))
        laplacian = np.eye(n, dtype=np.float32) - d_inv @ adjacency @ d_inv
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        supports_px = supports / float(gsd_m)
        tau = (supports_px ** 2) / 8.0
        low_tau = float((supports_px.min() ** 2) / 32.0)
        low = eigenvectors @ np.diag(np.exp(-low_tau * eigenvalues)) @ eigenvectors.T
        self.register_buffer("supports_m", torch.tensor(supports, dtype=torch.float32))
        self.register_buffer("supports_px", torch.tensor(supports_px, dtype=torch.float32))
        self.register_buffer("tau", torch.tensor(tau, dtype=torch.float32))
        self.register_buffer("low_pass", torch.tensor(low, dtype=torch.float32))
        for i, t in enumerate(tau.tolist()):
            band = t * eigenvalues * np.exp(-t * eigenvalues)
            matrix = eigenvectors @ np.diag(band) @ eigenvectors.T
            self.register_buffer(f"wavelet_{i}", torch.tensor(matrix, dtype=torch.float32))
        self.num_scales = len(tau)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs = [torch.einsum("nm,bmc->bnc", self.low_pass, x)]
        for i in range(self.num_scales):
            outs.append(torch.einsum("nm,bmc->bnc", getattr(self, f"wavelet_{i}"), x))
        return outs


class GraphWaveletFusion(nn.Module):
    def __init__(
        self,
        in_ch: int,
        hidden_ch: int,
        patch_size: int,
        supports_m: Sequence[float],
        gsd_m: float,
        wavelet_alpha_init: float = 0.03,
        wavelet_alpha_max: float = 0.20,
        enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.bounded = bool(bounded)
        self.proj = ConvBNAct(in_ch, hidden_ch, k=1, p=0)
        self.op = PhysicalScaleWaveletOp(patch_size, supports_m, gsd_m)
        self.linears = nn.ModuleList([nn.Linear(hidden_ch, hidden_ch) for _ in range(len(supports_m) + 1)])
        self.scale_gate = nn.Sequential(
            nn.Linear(hidden_ch, hidden_ch),
            nn.GELU(),
            nn.Linear(hidden_ch, len(supports_m) + 1),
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
            nn.Conv2d(hidden_ch, gate_hidden, 1),
            nn.GELU(),
            nn.Conv2d(gate_hidden, hidden_ch, 1),
            nn.Sigmoid(),
        )
        self.wavelet_alpha_max = float(wavelet_alpha_max)
        self.wavelet_alpha_logit = nn.Parameter(
            torch.tensor(
                residual_parameter_init(
                    wavelet_alpha_init, self.wavelet_alpha_max, self.bounded
                ),
                dtype=torch.float32,
            )
        )
        self.norm = nn.BatchNorm2d(hidden_ch)
        self.act = nn.GELU()

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.wavelet_alpha_logit.new_zeros(())
        return residual_amplitude(
            self.wavelet_alpha_logit, self.wavelet_alpha_max, self.bounded
        )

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
        acc = torch.zeros_like(nodes)
        for i, (wave, linear) in enumerate(zip(waves, self.linears)):
            acc = acc + attn[:, i].view(b, 1, 1) * linear(wave)
        wavelet = self.wavelet_out(acc.transpose(1, 2).reshape(b, c, h, w))
        y = base + self.residual_strength() * self.residual_gate(x) * wavelet
        return self.act(self.norm(y))


def _odd_kernel(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 else value + 1


class OrientationAdaptiveStripMixer(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        strip_k: int = 5,
        drop_path: float = 0.0,
        strip_alpha_init: float = 0.03,
        strip_alpha_max: float = 0.20,
        enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.bounded = bool(bounded)
        k = _odd_kernel(strip_k)
        k_long = _odd_kernel(2 * k - 1)
        self.pre = ConvBNAct(in_ch, out_ch, k=1, p=0)
        self.local_bypass = nn.Sequential(
            ConvBNAct(out_ch, out_ch, k=3, p=1, groups=out_ch),
            ConvBNAct(out_ch, out_ch, k=1, p=0, act=False),
        )
        self.h_short = ConvBNAct(out_ch, out_ch, k=(1, k), p=(0, k // 2), groups=out_ch)
        self.v_short = ConvBNAct(out_ch, out_ch, k=(k, 1), p=(k // 2, 0), groups=out_ch)
        self.h_long = ConvBNAct(out_ch, out_ch, k=(1, k_long), p=(0, k_long // 2), groups=out_ch)
        self.v_long = ConvBNAct(out_ch, out_ch, k=(k_long, 1), p=(k_long // 2, 0), groups=out_ch)
        self.orientation_gate = nn.Sequential(
            nn.Conv2d(3, max(8, out_ch // 4), 1),
            nn.GELU(),
            nn.Conv2d(max(8, out_ch // 4), 4, 1),
        )
        self.center_gate = nn.Sequential(
            nn.Linear(out_ch, out_ch), nn.GELU(), nn.Linear(out_ch, out_ch), nn.Sigmoid()
        )
        self.mix = ConvBNAct(out_ch, out_ch, k=1, p=0, act=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.drop_path = DropPath(drop_path)
        self.strip_alpha_max = float(strip_alpha_max)
        self.strip_alpha_logit = nn.Parameter(
            torch.tensor(
                residual_parameter_init(
                    strip_alpha_init, self.strip_alpha_max, self.bounded
                ),
                dtype=torch.float32,
            )
        )

    @staticmethod
    def _gradients(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gx = F.pad(z[..., 1:] - z[..., :-1], (0, 1, 0, 0))
        gy = F.pad(z[..., 1:, :] - z[..., :-1, :], (0, 0, 0, 1))
        return gx, gy

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.strip_alpha_logit.new_zeros(())
        return residual_amplitude(
            self.strip_alpha_logit, self.strip_alpha_max, self.bounded
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        b, c, h, w = x.shape
        base = x + self.local_bypass(x)
        if not self.enabled:
            # Preserve the stochastic RNG stream used by the full model so
            # subsequent batch augmentation/dropout draws remain seed-matched.
            if self.training and self.drop_path.drop_prob > 0.0:
                _ = self.drop_path(torch.zeros_like(base))
            return self.act(self.norm(base))
        scalar = x.mean(dim=1, keepdim=True)
        gx, gy = self._gradients(scalar)
        weights = torch.softmax(self.orientation_gate(torch.cat([scalar, gx.abs(), gy.abs()], dim=1)), dim=1)
        contexts = torch.stack(
            [self.h_short(x), self.v_short(x), self.h_long(x), self.v_long(x)], dim=1
        )
        context = (weights.unsqueeze(2) * contexts).sum(1)
        center_gate = self.center_gate(x[:, :, h // 2, w // 2]).view(b, c, 1, 1)
        oriented = self.mix(context * center_gate)
        return self.act(
            self.norm(base + self.residual_strength() * self.drop_path(oriented))
        )


class CrossModalDiscrepancyFusion(nn.Module):
    """Concatenation baseline plus a bounded discrepancy-aware correction."""
    def __init__(
        self,
        hsi_ch: int,
        lidar_ch: int,
        out_ch: int,
        cdr_alpha_init: float = 0.03,
        cdr_alpha_max: float = 0.25,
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
            nn.Conv2d(4 * out_ch, gate_hidden, 1),
            nn.GELU(),
            nn.Conv2d(gate_hidden, out_ch, 1),
            nn.Sigmoid(),
        )
        self.delta_residual = nn.Sequential(
            ConvBNAct(out_ch, out_ch, k=1, p=0),
            ConvBNAct(out_ch, out_ch, k=3, p=1, groups=out_ch),
            ConvBNAct(out_ch, out_ch, k=1, p=0, act=False),
        )
        self.cdr_alpha_max = float(cdr_alpha_max)
        self.cdr_alpha_logit = nn.Parameter(
            torch.tensor(
                residual_parameter_init(
                    cdr_alpha_init, self.cdr_alpha_max, self.bounded
                ),
                dtype=torch.float32,
            )
        )

    def residual_strength(self) -> torch.Tensor:
        if not self.enabled:
            return self.cdr_alpha_logit.new_zeros(())
        return residual_amplitude(
            self.cdr_alpha_logit, self.cdr_alpha_max, self.bounded
        )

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
            }
            return base, aux
        # Keep the stable concatenation trunk insulated from the auxiliary CDR
        # alignment objective.  The correction projections still learn, while
        # the main loss trains the upstream stems through ``base``.
        h = self.h_proj(hsi.detach())
        l = self.l_proj(lidar.detach())
        h_mu = h.mean((2, 3))
        l_mu = l.mean((2, 3))
        h_std = torch.sqrt(h.var((2, 3), unbiased=False) + 1e-6)
        l_std = torch.sqrt(l.var((2, 3), unbiased=False) + 1e-6)
        h_norm = (h - h_mu[:, :, None, None]) / h_std[:, :, None, None]
        l_norm = (l - l_mu[:, :, None, None]) / l_std[:, :, None, None]
        local_delta = (h_norm - l_norm).abs()
        stats = torch.cat([h_mu - l_mu, torch.log(h_std) - torch.log(l_std)], dim=1)
        ctx = self.stat_embed(stats).view(h.shape[0], h.shape[1], 1, 1).expand_as(h)
        gate = self.reliability(torch.cat([h, l, local_delta, ctx], dim=1))
        modality_mix = gate * h + (1.0 - gate) * l
        correction = modality_mix - base + 0.05 * self.delta_residual(local_delta)
        fused = base + self.residual_strength() * correction
        cy, cx = h.shape[2] // 2, h.shape[3] // 2
        local_gap = local_delta.mean((1, 2, 3))
        global_gap = stats.abs().mean(1)
        aux = {
            "h_center": h[:, :, cy, cx],
            "l_center": l[:, :, cy, cx],
            "stats": stats,
            "agreement": torch.exp(-local_gap.detach()),
            "heterogeneity_index": local_gap + global_gap,
            "reliability_mean": gate.mean((1, 2, 3)),
        }
        return fused, aux


def cross_modal_discrepancy_regularizer(aux: Dict[str, torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
    h = F.normalize(aux["h_center"], dim=1)
    l = F.normalize(aux["l_center"], dim=1)
    agreement = aux.get("agreement", torch.ones(h.shape[0], device=h.device, dtype=h.dtype)).detach()
    agreement = agreement / agreement.sum().clamp_min(1e-6)
    sample_term = (agreement * (h - l).pow(2).mean(1)).sum()
    proto_terms = []
    for cls in labels.unique():
        mask = labels == cls
        if int(mask.sum()) >= 2:
            proto_terms.append((h[mask].mean(0) - l[mask].mean(0)).pow(2).mean())
    proto_term = torch.stack(proto_terms).mean() if proto_terms else h.new_zeros(())
    return 0.60 * sample_term + 0.40 * proto_term


class DatasetGlobalResidual(nn.Module):
    """Single dataset-level gate with non-amplifying RMS residual control."""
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
            raise ValueError("Require 0 < residual_init < residual_max")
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
        return base + (
            self.effective_strength().to(residual.dtype)
            * float(self.progress)
            * controlled
        )


class GlobalGatedGraphWaveletFusion(GraphWaveletFusion):
    def __init__(
        self, in_ch: int, hidden_ch: int, patch_size: int,
        supports_m: Sequence[float], gsd_m: float,
        wavelet_alpha_init: float = 0.03,
        wavelet_alpha_max: float = 0.20,
        enabled: bool = True, bounded: bool = True,
    ):
        super().__init__(
            in_ch, hidden_ch, patch_size, supports_m, gsd_m,
            wavelet_alpha_init=wavelet_alpha_init,
            wavelet_alpha_max=wavelet_alpha_max,
            enabled=True, bounded=True,
        )
        del self.residual_gate
        del self.wavelet_alpha_logit
        self.residual = DatasetGlobalResidual(
            wavelet_alpha_init, wavelet_alpha_max,
            enabled=enabled, bounded=bounded,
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
        acc = torch.zeros_like(nodes)
        for i, (wave, linear) in enumerate(zip(waves, self.linears)):
            acc = acc + attn[:, i].view(b, 1, 1) * linear(wave)
        wavelet = self.wavelet_out(
            acc.transpose(1, 2).reshape(b, c, h, w)
        )
        return self.act(self.norm(self.residual(base, wavelet)))


class GlobalGatedOrientationStripMixer(OrientationAdaptiveStripMixer):
    def __init__(
        self, in_ch: int, out_ch: int, strip_k: int = 5,
        drop_path: float = 0.0, strip_alpha_init: float = 0.03,
        strip_alpha_max: float = 0.20, enabled: bool = True,
        bounded: bool = True,
    ):
        super().__init__(
            in_ch, out_ch, strip_k=strip_k, drop_path=drop_path,
            strip_alpha_init=strip_alpha_init,
            strip_alpha_max=strip_alpha_max,
            enabled=True, bounded=True,
        )
        del self.strip_alpha_logit
        self.residual = DatasetGlobalResidual(
            strip_alpha_init, strip_alpha_max,
            enabled=enabled, bounded=bounded,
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
        context = (weights.unsqueeze(2) * contexts).sum(1)
        center_gate = self.center_gate(
            x[:, :, h // 2, w // 2]
        ).view(b, c, 1, 1)
        oriented = self.mix(context * center_gate)
        return self.act(self.norm(self.residual(base, self.drop_path(oriented))))


class GlobalGatedCDRFusion(CrossModalDiscrepancyFusion):
    def __init__(
        self, hsi_ch: int, lidar_ch: int, out_ch: int,
        cdr_alpha_init: float = 0.03, cdr_alpha_max: float = 0.25,
        enabled: bool = True, bounded: bool = True,
    ):
        super().__init__(
            hsi_ch, lidar_ch, out_ch,
            cdr_alpha_init=cdr_alpha_init,
            cdr_alpha_max=cdr_alpha_max,
            enabled=True, bounded=True,
        )
        del self.cdr_alpha_logit
        self.residual = DatasetGlobalResidual(
            cdr_alpha_init, cdr_alpha_max,
            enabled=enabled, bounded=bounded,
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


class MainNoCenterCDRGWNet(nn.Module):
    """MUUFL interface around the same selected Houston CDR-GWNet trunk."""
    def __init__(
        self,
        hsi_channels: int,
        pca_channels: int,
        lidar_channels: int,
        num_classes: int,
        patch_size: int,
        base_ch: int,
        lidar_ch: int,
        graph_ch: int,
        urban_ch: int,
        dropout: float,
        drop_path: float,
        gsd_m: float,
        wavelet_supports_m: Sequence[float],
        strip_k: int,
        hetero_loss_w: float,
        cdr_alpha_init: float,
        cdr_alpha_max: float,
        wavelet_alpha_init: float,
        wavelet_alpha_max: float,
        strip_alpha_init: float,
        strip_alpha_max: float,
        urban_mix_init: float,
        urban_mix_max: float,
        cdr_enabled: bool = True,
        wavelet_enabled: bool = True,
        strip_enabled: bool = True,
        urban_enabled: bool = True,
        bounded_residual: bool = True,
        branch_warmup_epochs: int = 10,
        branch_ramp_epochs: int = 20,
    ):
        super().__init__()
        self.cdr_enabled = bool(cdr_enabled)
        self.wavelet_enabled = bool(wavelet_enabled)
        self.strip_enabled = bool(strip_enabled)
        self.urban_enabled = bool(urban_enabled)
        self.bounded_residual = bool(bounded_residual)
        self.hsi_stem = PlainHSIStem(hsi_channels, pca_channels, base_ch)
        self.lidar_stem = PlainLiDARStem(lidar_channels, lidar_ch)
        hsi_ch = 2 * base_ch
        fused_ch = hsi_ch + lidar_ch
        self.hetero = GlobalGatedCDRFusion(
            hsi_ch,
            lidar_ch,
            fused_ch,
            cdr_alpha_init=cdr_alpha_init,
            cdr_alpha_max=cdr_alpha_max,
            enabled=self.cdr_enabled,
            bounded=self.bounded_residual,
        )
        self.graph = GlobalGatedGraphWaveletFusion(
            fused_ch,
            graph_ch,
            patch_size,
            wavelet_supports_m,
            gsd_m,
            wavelet_alpha_init=wavelet_alpha_init,
            wavelet_alpha_max=wavelet_alpha_max,
            enabled=self.wavelet_enabled,
            bounded=self.bounded_residual,
        )
        strip_in_ch = fused_ch + graph_ch
        self.urban_strip = GlobalGatedOrientationStripMixer(
            strip_in_ch,
            urban_ch,
            strip_k=strip_k,
            drop_path=drop_path,
            strip_alpha_init=strip_alpha_init,
            strip_alpha_max=strip_alpha_max,
            enabled=self.strip_enabled,
            bounded=self.bounded_residual,
        )
        self.center_mlp = nn.Sequential(nn.Linear(fused_ch, base_ch), nn.GELU(), nn.LayerNorm(base_ch))
        fusion_dim = base_ch + base_ch + lidar_ch + graph_ch + urban_ch + base_ch
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        urban_vec_dim = urban_ch + graph_ch + base_ch
        self.urban_head = nn.Sequential(
            nn.Linear(urban_vec_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, len(URBAN_IDS)),
        )
        self.urban_mix_max = float(urban_mix_max)
        self.urban_mix_logit = nn.Parameter(
            torch.tensor(
                bounded_logit(urban_mix_init, self.urban_mix_max),
                dtype=torch.float32,
            )
        )
        self.urban_gate_logit = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.branch_warmup_epochs = max(0, int(branch_warmup_epochs))
        self.branch_ramp_epochs = max(1, int(branch_ramp_epochs))
        self._residual_progress = 1.0
        self.hetero_loss_w = float(hetero_loss_w)
        self.register_buffer("urban_class_ids", torch.tensor(URBAN_IDS, dtype=torch.long))
        self.register_buffer("metric_supports_m", torch.tensor(wavelet_supports_m, dtype=torch.float32))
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
        return {
            "cdr": self.hetero.residual_strength(),
            "wavelet": self.graph.residual_strength(),
            "strip": self.urban_strip.residual_strength(),
            "urban": self.urban_mix_strength(),
        }

    def gate_penalty(self) -> torch.Tensor:
        return torch.stack(tuple(self.component_gates().values())).sum()

    def fuse_urban_conditionals(
        self,
        logits: torch.Tensor,
        urban_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Refine within-urban probabilities while preserving urban mass."""
        log_probs = F.log_softmax(logits, dim=1)
        urban_main = logits.index_select(1, self.urban_class_ids)
        main_conditional = F.softmax(urban_main, dim=1)
        aux_conditional = F.softmax(urban_logits, dim=1)
        mix = self.urban_mix_strength()
        mixed_conditional = (
            (1.0 - mix) * main_conditional + mix * aux_conditional
        ).clamp_min(1e-8)
        urban_log_mass = torch.logsumexp(
            log_probs.index_select(1, self.urban_class_ids),
            dim=1,
            keepdim=True,
        )
        fused = log_probs.clone()
        fused[:, self.urban_class_ids] = urban_log_mass + mixed_conditional.log()
        return fused

    def forward(self, raw_hsi, pca_hsi, lidar, return_aux: bool = False):
        raw_feat, pca_feat = self.hsi_stem(raw_hsi, pca_hsi)
        lidar_feat = self.lidar_stem(lidar)
        hsi_feat = torch.cat([raw_feat, pca_feat], dim=1)
        graph_in, hetero_aux = self.hetero(hsi_feat, lidar_feat)
        graph_feat = self.graph(graph_in)
        strip_feat = self.urban_strip(torch.cat([graph_in, graph_feat], dim=1))
        _, _, h, w = graph_in.shape
        center_feat = self.center_mlp(graph_in[:, :, h // 2, w // 2])
        pooled = torch.cat(
            [
                raw_feat.mean((2, 3)),
                pca_feat.mean((2, 3)),
                lidar_feat.mean((2, 3)),
                graph_feat.mean((2, 3)),
                strip_feat.mean((2, 3)),
                center_feat,
            ],
            dim=1,
        )
        logits = self.head(pooled)
        urban_vec = torch.cat(
            [strip_feat[:, :, h // 2, w // 2], graph_feat[:, :, h // 2, w // 2], center_feat], dim=1
        )
        # The auxiliary classifier must not pull the shared trunk toward a
        # small hand-picked class subset.  It learns a conditional readout from
        # detached features; the main head remains responsible for the trunk.
        urban_logits = self.urban_head(urban_vec.detach())
        fused_logits = (
            self.fuse_urban_conditionals(logits, urban_logits)
            if self.urban_enabled
            else F.log_softmax(logits, dim=1)
        )
        if return_aux:
            return fused_logits, urban_logits, hetero_aux
        return fused_logits


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for parameter in self.shadow.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_state = model.state_dict()
        for key, value in self.shadow.state_dict().items():
            source = model_state[key].detach()
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(source, alpha=1.0 - self.decay)
            else:
                value.copy_(source)


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def compute_subset_class_weights(labels: np.ndarray, class_ids: Sequence[int]) -> torch.Tensor:
    remap = {int(cls): i for i, cls in enumerate(class_ids)}
    sub = np.asarray([remap[int(y)] for y in labels if int(y) in remap], dtype=np.int64)
    if not len(sub):
        return torch.ones(len(class_ids), dtype=torch.float32)
    counts = np.bincount(sub, minlength=len(class_ids)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def remap_subset_targets(labels: torch.Tensor, class_ids: Sequence[int]) -> torch.Tensor:
    lut = torch.full((max(class_ids) + 1,), -1, dtype=torch.long, device=labels.device)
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
    ce = F.cross_entropy(
        logits, labels, weight=class_weights, reduction="none", label_smoothing=label_smoothing
    )
    focus_mask = torch.zeros_like(labels, dtype=torch.bool)
    for cls in FOCUS_IDS:
        focus_mask |= labels == cls
    multiplier = torch.ones_like(ce)
    multiplier[focus_mask] *= 1.0 + focus_boost
    loss = (ce * multiplier).mean()

    urban_mask = torch.zeros_like(labels, dtype=torch.bool)
    for cls in URBAN_IDS:
        urban_mask |= labels == cls
    if urban_mask.any() and urban_aux_w > 0.0:
        targets = remap_subset_targets(labels[urban_mask], URBAN_IDS)
        aux = F.cross_entropy(
            urban_logits[urban_mask],
            targets,
            weight=urban_class_weights,
            label_smoothing=max(0.0, label_smoothing * 0.5),
        )
        loss = loss + urban_aux_w * aux
    return loss


def batch_patch_augment(
    raw: torch.Tensor,
    pca: torch.Tensor,
    lidar: torch.Tensor,
    hsi_noise_std: float,
    pca_noise_std: float,
    lidar_noise_std: float,
    hsi_noise_prob: float,
    lidar_noise_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = raw.shape[0]
    rotations = torch.randint(0, 4, (batch,), device=raw.device)
    flip_h = torch.rand(batch, device=raw.device) < 0.5
    flip_v = torch.rand(batch, device=raw.device) < 0.5

    def transform(x: torch.Tensor) -> torch.Tensor:
        result = torch.empty_like(x)
        for k in range(4):
            idx = torch.nonzero(rotations == k, as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            z = x.index_select(0, idx)
            if k:
                z = torch.rot90(z, k=k, dims=(-2, -1))
            hm = flip_h.index_select(0, idx).view(-1, 1, 1, 1)
            vm = flip_v.index_select(0, idx).view(-1, 1, 1, 1)
            z = torch.where(hm, torch.flip(z, (-1,)), z)
            z = torch.where(vm, torch.flip(z, (-2,)), z)
            result.index_copy_(0, idx, z)
        return result

    raw, pca, lidar = transform(raw), transform(pca), transform(lidar)
    hsi_mask = (
        torch.rand(batch, 1, 1, 1, device=raw.device) < hsi_noise_prob
    ).to(raw.dtype)
    lidar_mask = (
        torch.rand(batch, 1, 1, 1, device=raw.device) < lidar_noise_prob
    ).to(lidar.dtype)
    raw = raw + hsi_mask * torch.randn_like(raw) * hsi_noise_std
    pca = pca + hsi_mask * torch.randn_like(pca) * pca_noise_std
    lidar = lidar + lidar_mask * torch.randn_like(lidar) * lidar_noise_std
    return raw, pca, lidar


def make_model(args, prepared: PreparedScene) -> MainNoCenterCDRGWNet:
    supports = [float(x.strip()) for x in args.wavelet_supports_m.split(",") if x.strip()]
    return MainNoCenterCDRGWNet(
        hsi_channels=prepared.hsi.shape[-1],
        pca_channels=prepared.pca.shape[-1],
        lidar_channels=prepared.lidar.shape[-1],
        num_classes=len(CLASS_NAMES),
        patch_size=args.patch_size,
        base_ch=args.base_ch,
        lidar_ch=args.lidar_ch,
        graph_ch=args.graph_ch,
        urban_ch=args.urban_ch,
        dropout=args.dropout,
        drop_path=args.drop_path,
        gsd_m=args.gsd_m,
        wavelet_supports_m=supports,
        strip_k=args.strip_k,
        hetero_loss_w=args.hetero_loss_w,
        cdr_alpha_init=args.cdr_alpha_init,
        cdr_alpha_max=args.cdr_alpha_max,
        wavelet_alpha_init=args.wavelet_alpha_init,
        wavelet_alpha_max=args.wavelet_alpha_max,
        strip_alpha_init=args.strip_alpha_init,
        strip_alpha_max=args.strip_alpha_max,
        urban_mix_init=args.urban_mix_init,
        urban_mix_max=args.urban_mix_max,
        cdr_enabled=bool(getattr(args, "cdr_enabled", True)),
        wavelet_enabled=bool(getattr(args, "wavelet_enabled", True)),
        strip_enabled=bool(getattr(args, "strip_enabled", True)),
        urban_enabled=bool(getattr(args, "urban_enabled", True)),
        bounded_residual=bool(getattr(args, "bounded_residual", True)),
        branch_warmup_epochs=int(getattr(args, "branch_warmup_epochs", 10)),
        branch_ramp_epochs=int(getattr(args, "branch_ramp_epochs", 20)),
    )


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def train_one_epoch(
    model: MainNoCenterCDRGWNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    ema: Optional[ModelEMA],
    scaler,
    class_weights: torch.Tensor,
    urban_class_weights: torch.Tensor,
    args,
    epoch: int,
) -> float:
    if hasattr(model, "set_training_epoch"):
        model.set_training_epoch(epoch)
    if ema is not None and hasattr(ema.shadow, "set_training_epoch"):
        ema.shadow.set_training_epoch(epoch)
    model.train()
    total_loss, total = 0.0, 0
    amp = bool(args.amp and device.type == "cuda")
    for raw, pca, lidar, labels in loader:
        raw = raw.to(device, non_blocking=True)
        pca = pca.to(device, non_blocking=True)
        lidar = lidar.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        raw, pca, lidar = batch_patch_augment(
            raw,
            pca,
            lidar,
            hsi_noise_std=args.hsi_noise_std,
            pca_noise_std=args.pca_noise_std,
            lidar_noise_std=args.lidar_noise_std,
            hsi_noise_prob=args.hsi_noise_prob,
            lidar_noise_prob=args.lidar_noise_prob,
        )
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            logits, urban_logits, aux = model(raw, pca, lidar, return_aux=True)
            effective_urban_aux_w = (
                args.urban_aux_w
                * float(getattr(model, "_residual_progress", 1.0))
                * model.urban_gate_activity().detach()
            )
            loss = compute_train_loss(
                logits,
                urban_logits,
                labels,
                class_weights,
                urban_class_weights,
                args.label_smoothing,
                effective_urban_aux_w,
                args.focus_boost,
            )
            warm = min(1.0, epoch / max(1, args.regularizer_warmup))
            loss = loss + (
                warm
                * model.hetero_loss_w
                * model.hetero.gate_activity()
                * cross_modal_discrepancy_regularizer(aux, labels)
            )
            if args.gate_penalty_w > 0.0:
                loss = loss + (
                    args.gate_penalty_w
                    * float(getattr(model, "_residual_progress", 1.0))
                    * model.gate_penalty()
                )
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        if ema is not None:
            ema.update(model)
        total_loss += float(loss.detach()) * labels.numel()
        total += labels.numel()
    return total_loss / max(1, total)


@torch.no_grad()
def infer(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool):
    model.eval()
    ys, ps, coords = [], [], []
    for batch in loader:
        raw, pca, lidar, labels = batch[:4]
        raw = raw.to(device, non_blocking=True)
        pca = pca.to(device, non_blocking=True)
        lidar = lidar.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(raw, pca, lidar)
        ys.append(np.asarray(labels, dtype=np.int64))
        ps.append(logits.argmax(1).cpu().numpy())
        if len(batch) == 5:
            coords.append(batch[4].numpy())
    y = np.concatenate(ys) if ys else np.empty(0, dtype=np.int64)
    p = np.concatenate(ps) if ps else np.empty(0, dtype=np.int64)
    c = np.concatenate(coords) if coords else None
    return y, p, c


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> EvalResult:
    labels = np.arange(len(CLASS_NAMES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    denom = cm.sum(1)
    per = np.divide(np.diag(cm), denom, out=np.zeros(len(labels), dtype=float), where=denom > 0)
    return EvalResult(
        oa=float((y_true == y_pred).mean()),
        aa=float(per.mean()),
        kappa=float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        per_class=per,
        conf_mat=cm,
        y_true=y_true,
        y_pred=y_pred,
    )


def group_mean(per_class: np.ndarray, ids: Sequence[int]) -> float:
    return float(np.asarray(per_class)[list(ids)].mean())


def make_scheduler(optimizer, epochs: int, warmup: int):
    eta = 0.05

    def factor(index: int) -> float:
        epoch = index + 1
        if warmup > 0 and epoch <= warmup:
            return max(0.10, epoch / warmup)
        progress = (epoch - warmup) / max(1, epochs - warmup)
        progress = min(1.0, max(0.0, progress))
        return eta + (1.0 - eta) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def fit_model(
    args,
    prepared: PreparedScene,
    cache: ScenePatchCache,
    train_coords: np.ndarray,
    train_labels: np.ndarray,
    val_coords: Optional[np.ndarray],
    val_labels: Optional[np.ndarray],
    device: torch.device,
    seed: int,
    epochs: int,
) -> Tuple[Dict[str, torch.Tensor], int, Optional[EvalResult]]:
    set_seed(seed)
    train_ds = PatchDataset(cache, train_coords, train_labels)
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, device)
    val_loader = None
    if val_coords is not None and len(val_coords):
        val_ds = PatchDataset(cache, val_coords, val_labels)
        val_loader = make_loader(val_ds, args.eval_batch_size, False, args.num_workers, device)

    model = make_model(args, prepared).to(device)
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0.0 else None
    class_weights = compute_class_weights(train_labels, len(CLASS_NAMES)).to(device)
    urban_weights = compute_subset_class_weights(train_labels, URBAN_IDS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, epochs, args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"))

    best_score = -float("inf")
    best_epoch = epochs
    best_result = None
    best_state = None
    amp = bool(args.amp and device.type == "cuda")
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(
            model, train_loader, optimizer, device, ema, scaler, class_weights, urban_weights, args, epoch
        )
        scheduler.step()
        if val_loader is not None:
            eval_model = ema.shadow if ema is not None else model
            y_true, y_pred, _ = infer(eval_model, val_loader, device, amp)
            result = compute_metrics(y_true, y_pred)
            # The inner validation split is class-balanced.  Do not count the
            # same rare focus classes again: the original score did so twice
            # and selected checkpoints that sacrificed common-class accuracy.
            score = 0.45 * result.oa + 0.35 * result.aa + 0.20 * result.kappa
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_result = result
                source = ema.shadow if ema is not None else model
                best_state = {k: v.detach().cpu().clone() for k, v in source.state_dict().items()}
        if epoch == 1 or epoch % args.print_every == 0 or epoch == epochs:
            message = f"epoch {epoch:03d}/{epochs} | loss={loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}"
            if val_loader is not None:
                message += (
                    f" | val_OA={result.oa:.4f} | val_AA={result.aa:.4f}"
                    f" | val_Kappa={result.kappa:.4f}"
                )
            print(message)

    if val_loader is None:
        source = ema.shadow if ema is not None else model
        best_state = {k: v.detach().cpu().clone() for k, v in source.state_dict().items()}
    del model, ema, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_state, best_epoch, best_result


def label_map(shape: Tuple[int, int], coords: np.ndarray, pred: np.ndarray) -> np.ndarray:
    result = np.zeros(shape, dtype=np.int16)
    result[coords[:, 0], coords[:, 1]] = pred.astype(np.int16) + 1
    return result


def save_map(path: Path, image: np.ndarray, title: str) -> None:
    colors = np.vstack([np.zeros((1, 3), dtype=np.float32), CLASS_COLORS])
    fig, ax = plt.subplots(figsize=(7.2, 9.8), dpi=300)
    ax.imshow(image, cmap=ListedColormap(colors), vmin=0, vmax=len(CLASS_NAMES), interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout(pad=0.15)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_run(
    run_dir: Path,
    model_state: Dict[str, torch.Tensor],
    metrics: EvalResult,
    split: Split,
    all_coords: np.ndarray,
    all_pred: np.ndarray,
    shape: Tuple[int, int],
    manifest: dict,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model_state, "manifest": manifest}, run_dir / "final_ema_checkpoint.pt")
    payload = {
        "OA": metrics.oa,
        "AA": metrics.aa,
        "Kappa": metrics.kappa,
        "focus_mean": group_mean(metrics.per_class, FOCUS_IDS),
        "urban_mean": group_mean(metrics.per_class, URBAN_IDS),
        "per_class_accuracy": {CLASS_NAMES[i]: float(metrics.per_class[i]) for i in range(len(CLASS_NAMES))},
    }
    (run_dir / "run_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (run_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (run_dir / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "class_name", "accuracy"])
        for i, value in enumerate(metrics.per_class, 1):
            writer.writerow([i, CLASS_NAMES[i - 1], f"{value:.8f}"])
    np.save(run_dir / "test_predictions.npy", metrics.y_pred)
    test_image = label_map(shape, split.test_coords, metrics.y_pred)
    all_image = label_map(shape, all_coords, all_pred)
    save_map(run_dir / "classification_map_test.png", test_image, "CDR-GWNet Test Classification")
    save_map(run_dir / "classification_map_all_labeled.png", all_image, "CDR-GWNet Classification Map")


def save_summary(
    output_dir: Path,
    results: Sequence[EvalResult],
    method_label: str = "CDR-GWNet",
) -> dict:
    summary = output_dir / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    oa = np.asarray([r.oa for r in results])
    aa = np.asarray([r.aa for r in results])
    kp = np.asarray([r.kappa for r in results])
    pc = np.stack([r.per_class for r in results])
    ddof = 1 if len(results) > 1 else 0
    payload = {
        "method": method_label,
        "runs": len(results),
        "OA_mean": float(oa.mean()),
        "OA_std": float(oa.std(ddof=ddof)),
        "AA_mean": float(aa.mean()),
        "AA_std": float(aa.std(ddof=ddof)),
        "Kappa_mean": float(kp.mean()),
        "Kappa_std": float(kp.std(ddof=ddof)),
        "per_class_mean": pc.mean(0).tolist(),
        "per_class_std": pc.std(0, ddof=ddof).tolist(),
    }
    (summary / "summary_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        f"{method_label} ({len(results)} runs)",
        f"OA    = {oa.mean():.4f} ± {oa.std(ddof=ddof):.4f}",
        f"AA    = {aa.mean():.4f} ± {aa.std(ddof=ddof):.4f}",
        f"Kappa = {kp.mean():.4f} ± {kp.std(ddof=ddof):.4f}",
        "Per-class mean ± std",
    ]
    for i, name in enumerate(CLASS_NAMES):
        lines.append(f"{i + 1:02d}. {name:22s}: {pc[:, i].mean():.4f} ± {pc[:, i].std(ddof=ddof):.4f}")
    text = "\n".join(lines) + "\n"
    (summary / "summary_metrics.txt").write_text(text, encoding="utf-8")
    with (summary / "per_class_overall.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "class_name", "mean", "sample_std"])
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow([
                i + 1,
                name,
                f"{pc[:, i].mean():.8f}",
                f"{pc[:, i].std(ddof=ddof):.8f}",
            ])
    print("\n" + text)
    return payload


def save_ablation_comparison(
    output_root: Path,
    all_records: Dict[str, List[dict]],
) -> List[dict]:
    """Write paired-seed aggregate, run-level, strength, and class tables."""
    comparison = output_root / "comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    ddof = 1 if all(len(records) > 1 for records in all_records.values()) else 0
    full = None
    if "full" in all_records:
        full = {
            metric: np.asarray(
                [record["metrics"].__getattribute__(metric) for record in all_records["full"]],
                dtype=np.float64,
            )
            for metric in ("oa", "aa", "kappa")
        }

    rows: List[dict] = []
    for variant, records in all_records.items():
        metrics = [record["metrics"] for record in records]
        arrays = {
            "OA": np.asarray([item.oa for item in metrics], dtype=np.float64),
            "AA": np.asarray([item.aa for item in metrics], dtype=np.float64),
            "Kappa": np.asarray([item.kappa for item in metrics], dtype=np.float64),
            "focus": np.asarray(
                [group_mean(item.per_class, FOCUS_IDS) for item in metrics],
                dtype=np.float64,
            ),
            "urban": np.asarray(
                [group_mean(item.per_class, URBAN_IDS) for item in metrics],
                dtype=np.float64,
            ),
            "selected_epoch": np.asarray(
                [record["selected_epoch"] for record in records], dtype=np.float64
            ),
        }
        row = {
            "variant": variant,
            "label": ABLATION_CONFIGS[variant]["label"],
            "changed_factor": ABLATION_CONFIGS[variant]["changed_factor"],
            "runs": len(records),
            "parameters": int(records[0]["parameters"]),
        }
        for metric, values in arrays.items():
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=ddof))
        for display, key in (("OA", "oa"), ("AA", "aa"), ("Kappa", "kappa")):
            if full is None:
                row[f"{display}_drop_vs_full"] = None
                row[f"{display}_drop_std"] = None
            else:
                paired_drop = full[key] - arrays[display]
                row[f"{display}_drop_vs_full"] = float(paired_drop.mean())
                row[f"{display}_drop_std"] = float(paired_drop.std(ddof=ddof))
        rows.append(row)

    payload = {
        "method": "MUUFL global-gated adaptive CDR-GWNet factor ablation",
        "reporting": "mean ± sample standard deviation over three matched splits/seeds",
        "capacity_control": (
            "All variants instantiate the same modules and total parameter count; "
            "disabled residual corrections return zero."
        ),
        "rows": rows,
    }
    (comparison / "ablation_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    with (comparison / "ablation_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        header = ["variant", "label", "changed_factor", "runs", "parameters"]
        for metric in ("OA", "AA", "Kappa", "focus", "urban", "selected_epoch"):
            header.extend([f"{metric}_mean", f"{metric}_sample_std"])
        for metric in ("OA", "AA", "Kappa"):
            header.extend([f"{metric}_drop_vs_full", f"{metric}_drop_sample_std"])
        writer.writerow(header)
        for row in rows:
            values = [
                row["variant"],
                row["label"],
                row["changed_factor"],
                row["runs"],
                row["parameters"],
            ]
            for metric in ("OA", "AA", "Kappa", "focus", "urban", "selected_epoch"):
                values.extend([
                    f"{row[f'{metric}_mean']:.8f}",
                    f"{row[f'{metric}_std']:.8f}",
                ])
            for metric in ("OA", "AA", "Kappa"):
                drop = row[f"{metric}_drop_vs_full"]
                drop_std = row[f"{metric}_drop_std"]
                values.extend([
                    "" if drop is None else f"{drop:.8f}",
                    "" if drop_std is None else f"{drop_std:.8f}",
                ])
            writer.writerow(values)

    with (comparison / "ablation_run_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "variant", "run_id", "split_file", "model_seed", "selected_epoch",
            "OA", "AA", "Kappa", "focus", "urban",
        ])
        for variant, records in all_records.items():
            for record in records:
                metric = record["metrics"]
                writer.writerow([
                    variant,
                    record["run_id"],
                    record["split_file"],
                    record["model_seed"],
                    record["selected_epoch"],
                    f"{metric.oa:.8f}",
                    f"{metric.aa:.8f}",
                    f"{metric.kappa:.8f}",
                    f"{group_mean(metric.per_class, FOCUS_IDS):.8f}",
                    f"{group_mean(metric.per_class, URBAN_IDS):.8f}",
                ])

    with (comparison / "ablation_per_class.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["variant", "class_id", "class_name", "mean", "sample_std"])
        for variant, records in all_records.items():
            values = np.stack([record["metrics"].per_class for record in records])
            for class_id, class_name in enumerate(CLASS_NAMES):
                writer.writerow([
                    variant,
                    class_id + 1,
                    class_name,
                    f"{values[:, class_id].mean():.8f}",
                    f"{values[:, class_id].std(ddof=ddof):.8f}",
                ])

    strength_names = ("cdr", "wavelet", "strip", "urban")
    with (comparison / "learned_component_strengths.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "variant", "component", "mean", "sample_std", "run_values"
        ])
        for variant, records in all_records.items():
            for component in strength_names:
                values = np.asarray(
                    [record["component_strengths"][component] for record in records],
                    dtype=np.float64,
                )
                writer.writerow([
                    variant,
                    component,
                    f"{values.mean():.8f}",
                    f"{values.std(ddof=ddof):.8f}",
                    ";".join(f"{value:.8f}" for value in values),
                ])

    with (comparison / "learned_global_gates.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "variant", "component", "mean", "sample_std", "run_values"
        ])
        for variant, records in all_records.items():
            for component in strength_names:
                values = np.asarray(
                    [record["component_gates"][component] for record in records],
                    dtype=np.float64,
                )
                writer.writerow([
                    variant,
                    component,
                    f"{values.mean():.8f}",
                    f"{values.std(ddof=ddof):.8f}",
                    ";".join(f"{value:.8f}" for value in values),
                ])

    with (comparison / "ablation_comparison.md").open(
        "w", encoding="utf-8"
    ) as file:
        file.write(
            "# MUUFL Global-Gated Adaptive CDR-GWNet Ablation\n\n"
            "Three matched splits/seeds; all dispersions are sample standard "
            "deviations (`ddof=1`).\n\n"
            "| Variant | OA | AA | Kappa | Focus | Urban | OA drop vs full |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
        )
        for row in rows:
            drop = row["OA_drop_vs_full"]
            drop_text = "n/a" if drop is None else f"{drop:.4f}"
            file.write(
                f"| {row['variant']} | "
                f"{row['OA_mean']:.4f} ± {row['OA_std']:.4f} | "
                f"{row['AA_mean']:.4f} ± {row['AA_std']:.4f} | "
                f"{row['Kappa_mean']:.4f} ± {row['Kappa_std']:.4f} | "
                f"{row['focus_mean']:.4f} ± {row['focus_std']:.4f} | "
                f"{row['urban_mean']:.4f} ± {row['urban_std']:.4f} | "
                f"{drop_text} |\n"
            )

    x = np.arange(len(rows), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    styles = (
        ("OA", -0.18, "#2E86AB"),
        ("AA", 0.0, "#F18F01"),
        ("Kappa", 0.18, "#3B8C6E"),
    )
    all_means = []
    for metric, offset, color in styles:
        means = np.asarray([row[f"{metric}_mean"] for row in rows])
        stds = np.asarray([row[f"{metric}_std"] for row in rows])
        all_means.extend(means.tolist())
        ax.errorbar(
            x + offset, means, yerr=stds, fmt="o", color=color,
            capsize=4, linewidth=1.6, markersize=6, label=metric,
        )
    lower = max(0.0, min(all_means) - 0.03)
    upper = min(1.0, max(all_means) + 0.02)
    ax.set_ylim(lower, upper if upper > lower else min(1.0, lower + 0.05))
    ax.set_xticks(x)
    ax.set_xticklabels([row["variant"] for row in rows], rotation=18)
    ax.set_ylabel("Score")
    ax.set_title("MUUFL Global-Gated CDR-GWNet Ablation (Mean ± Sample Std)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(comparison / "ablation_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if "full" in all_records and "full_repeat" in all_records:
        diagnostics = {}
        for metric in ("oa", "aa", "kappa"):
            first = np.asarray(
                [getattr(record["metrics"], metric) for record in all_records["full"]]
            )
            repeat = np.asarray(
                [getattr(record["metrics"], metric) for record in all_records["full_repeat"]]
            )
            diagnostics[metric] = {
                "paired_difference": (repeat - first).tolist(),
                "maximum_absolute_difference": float(np.max(np.abs(repeat - first))),
            }
        (comparison / "full_repeat_diagnostic.json").write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8"
        )
    return rows


def run_one(args, scene: Scene, device: torch.device, run_id: int) -> dict:
    print("\n" + "#" * 88)
    print(
        f"[VARIANT {args.ablation_variant}] "
        f"[GLOBAL RUN {run_id}/{args.runs}]"
    )
    split = get_canonical_split(
        scene.labels, args.split_dir, run_id, args.split_seed, args.train_per_class
    )
    prepared = fit_train_only(scene, split, args.pca_dim)
    cache = ScenePatchCache(prepared, args.patch_size)

    print(
        "\n[STAGE A] Multi-fold training-only epoch selection; "
        "test pixels remain untouched"
    )
    fold_epochs: List[int] = []
    fold_results: List[EvalResult] = []
    for fold_id in range(args.selection_folds):
        fold_seed = args.split_seed + 1000 + 101 * run_id + 1009 * fold_id
        train_idx, val_idx = stratified_inner_split(
            split, args.val_ratio, fold_seed
        )
        print(
            f"\n[SELECTION FOLD {fold_id + 1}/{args.selection_folds}] "
            f"train={len(train_idx)}, val={len(val_idx)}"
        )
        _, fold_epoch, fold_result = fit_model(
            args,
            prepared,
            cache,
            split.train_coords[train_idx],
            split.train_labels[train_idx],
            split.train_coords[val_idx],
            split.train_labels[val_idx],
            device,
            seed=args.model_seed + run_id - 1 + 1000 * fold_id,
            epochs=args.epochs,
        )
        fold_epochs.append(int(fold_epoch))
        fold_results.append(fold_result)

    selected_epoch = int(np.rint(np.median(np.asarray(fold_epochs))))
    selected_epoch = max(args.min_final_epochs, selected_epoch)
    selected_epoch = min(args.epochs, selected_epoch)
    mean_val_oa = float(np.mean([result.oa for result in fold_results]))
    mean_val_aa = float(np.mean([result.aa for result in fold_results]))
    mean_val_kappa = float(np.mean([result.kappa for result in fold_results]))
    print(
        f"[STAGE A AGGREGATE] fold_epochs={fold_epochs} | "
        f"median_selected_epoch={selected_epoch} | "
        f"mean_best_val_OA={mean_val_oa:.4f} | "
        f"mean_best_val_AA={mean_val_aa:.4f} | "
        f"mean_best_val_Kappa={mean_val_kappa:.4f}"
    )

    print("\n[STAGE B] Fresh single-model training on all official training pixels")
    state, _, _ = fit_model(
        args,
        prepared,
        cache,
        split.train_coords,
        split.train_labels,
        None,
        None,
        device,
        seed=args.model_seed + 10000 + run_id - 1,
        epochs=selected_epoch,
    )

    print("\n[STAGE C] Final test inference with one EMA checkpoint")
    model = make_model(args, prepared).to(device)
    model.load_state_dict(state, strict=True)
    model.set_training_epoch(selected_epoch)
    component_gates = {
        key: float(value.detach().cpu())
        for key, value in model.component_gates().items()
    }
    component_strengths = {
        key: float(value.detach().cpu())
        for key, value in model.component_strengths().items()
    }
    print(f"[LEARNED GLOBAL GATES] {component_gates}")
    print(f"[LEARNED COMPONENT STRENGTHS] {component_strengths}")
    test_ds = PatchDataset(cache, split.test_coords, split.test_labels, return_coords=True)
    test_loader = make_loader(test_ds, args.eval_batch_size, False, args.num_workers, device)
    y_true, y_pred, _ = infer(model, test_loader, device, bool(args.amp and device.type == "cuda"))
    metrics = compute_metrics(y_true, y_pred)
    print(f"[RUN {run_id:02d}] OA={metrics.oa:.4f} | AA={metrics.aa:.4f} | Kappa={metrics.kappa:.4f}")
    print("[TEST] Per-class accuracy")
    for i, value in enumerate(metrics.per_class):
        print(f"  {i + 1:02d}. {CLASS_NAMES[i]:22s}: {value:.4f}")

    run_dir = Path(args.output_dir).expanduser().resolve() / f"run_{run_id:02d}"
    parameters = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    manifest = {
        "method": "MUUFL global-gated adaptive CDR-GWNet factor ablation",
        "script": Path(__file__).name,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ablation_variant": args.ablation_variant,
        "ablation_label": ABLATION_CONFIGS[args.ablation_variant]["label"],
        "changed_factor": ABLATION_CONFIGS[args.ablation_variant]["changed_factor"],
        "trunk": "Houston-isomorphic no-center CDR-GWNet",
        "run_id": run_id,
        "split_file": str(split.path),
        "train_per_class": args.train_per_class,
        "train_count": int(len(split.train_coords)),
        "test_count": int(len(split.test_coords)),
        "selected_epoch": selected_epoch,
        "selection_fold_epochs": fold_epochs,
        "selection_mean_best_metrics": {
            "OA": mean_val_oa,
            "AA": mean_val_aa,
            "Kappa": mean_val_kappa,
        },
        "model_seed": args.model_seed + 10000 + run_id - 1,
        "data_file": str(scene.mat_path),
        "preprocessing": prepared.metadata,
        "test_label_usage": "Final metrics only; never used for preprocessing, training, or epoch selection.",
        "architecture": {
            "patch_size": args.patch_size,
            "base_ch": args.base_ch,
            "lidar_ch": args.lidar_ch,
            "graph_ch": args.graph_ch,
            "urban_ch": args.urban_ch,
            "gsd_m": args.gsd_m,
            "wavelet_supports_m": args.wavelet_supports_m,
            "strip_k": args.strip_k,
            "cdr_enabled": args.cdr_enabled,
            "wavelet_enabled": args.wavelet_enabled,
            "strip_enabled": args.strip_enabled,
            "urban_enabled": args.urban_enabled,
            "bounded_residual": args.bounded_residual,
            "learned_global_gates": component_gates,
            "learned_component_strengths": component_strengths,
        },
        "arguments": vars(args),
        "torch": torch.__version__,
        "device": str(device),
        "trainable_parameters": parameters,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    light_metrics = {
        "OA": metrics.oa,
        "AA": metrics.aa,
        "Kappa": metrics.kappa,
        "focus_mean": group_mean(metrics.per_class, FOCUS_IDS),
        "urban_mean": group_mean(metrics.per_class, URBAN_IDS),
        "per_class_accuracy": {
            CLASS_NAMES[i]: float(metrics.per_class[i])
            for i in range(len(CLASS_NAMES))
        },
        "learned_component_strengths": component_strengths,
        "learned_global_gates": component_gates,
    }
    (run_dir / "run_metrics.json").write_text(
        json.dumps(light_metrics, indent=2), encoding="utf-8"
    )
    (run_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    if args.save_artifacts:
        all_coords = np.argwhere(scene.labels > 0).astype(np.int32)
        all_labels = (
            scene.labels[all_coords[:, 0], all_coords[:, 1]].astype(np.int64) - 1
        )
        all_ds = PatchDataset(cache, all_coords, all_labels, return_coords=True)
        all_loader = make_loader(
            all_ds, args.eval_batch_size, False, args.num_workers, device
        )
        _, all_pred, out_coords = infer(
            model,
            all_loader,
            device,
            bool(args.amp and device.type == "cuda"),
        )
        save_run(
            run_dir,
            state,
            metrics,
            split,
            out_coords,
            all_pred,
            scene.labels.shape,
            manifest,
        )
        del all_loader
    del model, test_loader, prepared, cache
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "run_id": int(run_id),
        "split_file": str(split.path),
        "model_seed": int(args.model_seed + 10000 + run_id - 1),
        "selected_epoch": int(selected_epoch),
        "component_strengths": component_strengths,
        "component_gates": component_gates,
        "parameters": parameters,
        "metrics": metrics,
    }


def _dummy_prepared(
    hsi_channels: int,
    pca_channels: int,
    lidar_channels: int,
) -> PreparedScene:
    return PreparedScene(
        hsi=np.zeros((1, 1, hsi_channels), dtype=np.float32),
        pca=np.zeros((1, 1, pca_channels), dtype=np.float32),
        lidar=np.zeros((1, 1, lidar_channels), dtype=np.float32),
        metadata={},
    )


def validate_ablation_models(
    args,
    variants: Sequence[str],
    hsi_channels: int,
    pca_channels: int,
    lidar_channels: int,
    backward: bool = False,
) -> Dict[str, int]:
    """Verify switches, zeroed paths, shapes, and capacity before training."""
    device = torch.device("cpu")
    prepared = _dummy_prepared(hsi_channels, pca_channels, lidar_channels)
    parameter_counts: Dict[str, int] = {}
    full_initial_state = None
    for variant in variants:
        variant_args = configure_ablation(args, variant)
        set_seed(314159)
        model = make_model(variant_args, prepared).to(device)
        config = ABLATION_CONFIGS[variant]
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
                f"{variant}: switch propagation failed: "
                f"expected={expected_flags}, observed={observed_flags}"
            )
        parameter_counts[variant] = sum(
            parameter.numel() for parameter in model.parameters()
        )
        raw = torch.zeros(
            2 if backward else 1,
            hsi_channels,
            args.patch_size,
            args.patch_size,
        )
        pca = torch.zeros(
            raw.shape[0], pca_channels, args.patch_size, args.patch_size
        )
        lidar = torch.zeros(
            raw.shape[0], lidar_channels, args.patch_size, args.patch_size
        )
        if backward:
            logits, urban, aux = model(raw, pca, lidar, return_aux=True)
            loss = logits.square().mean()
            if variant_args.urban_enabled:
                loss = loss + urban.square().mean()
            if variant_args.cdr_enabled:
                loss = loss + cross_modal_discrepancy_regularizer(
                    aux, torch.tensor([0, 1])
                )
            loss.backward()
        else:
            model.eval()
            with torch.inference_mode():
                logits, urban, aux = model(
                    raw, pca, lidar, return_aux=True
                )
        if tuple(logits.shape) != (raw.shape[0], len(CLASS_NAMES)):
            raise RuntimeError(f"{variant}: invalid logits shape {tuple(logits.shape)}")
        if tuple(urban.shape) != (raw.shape[0], len(URBAN_IDS)):
            raise RuntimeError(f"{variant}: invalid urban shape {tuple(urban.shape)}")
        if "heterogeneity_index" not in aux:
            raise RuntimeError(f"{variant}: incomplete CDR auxiliary contract")
        strengths = {
            key: float(value.detach())
            for key, value in model.component_strengths().items()
        }
        enabled_map = {
            "cdr": variant_args.cdr_enabled,
            "wavelet": variant_args.wavelet_enabled,
            "strip": variant_args.strip_enabled,
            "urban": variant_args.urban_enabled,
        }
        for component, enabled in enabled_map.items():
            if enabled and not strengths[component] > 0.0:
                raise RuntimeError(
                    f"{variant}: enabled {component} has non-positive strength"
                )
            if not enabled and abs(strengths[component]) > 1e-12:
                raise RuntimeError(
                    f"{variant}: disabled {component} strength is not zero"
                )
        current_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        if variant == "full":
            full_initial_state = current_state
        if variant == "full_repeat" and full_initial_state is not None:
            unequal = [
                key for key in full_initial_state
                if not torch.equal(full_initial_state[key], current_state[key])
            ]
            if unequal:
                raise RuntimeError(
                    f"full_repeat initial state differs from full: {unequal[:5]}"
                )
        print(
            f"[MODEL CHECK PASS] {variant:<20s} "
            f"params={parameter_counts[variant]:,} strengths={strengths}"
        )
        del model
    if len(set(parameter_counts.values())) != 1:
        raise RuntimeError(
            f"Capacity-control failure: parameter counts differ: {parameter_counts}"
        )
    return parameter_counts


def self_test(args) -> None:
    variants = parse_variants(args.variants)
    validate_ablation_models(
        args,
        variants,
        hsi_channels=64,
        pca_channels=30,
        lidar_channels=2,
        backward=True,
    )
    print("[SELF-TEST PASS] all requested ablation paths completed forward/backward")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        "Global-gated adaptive CDR-GWNet ablation for MUUFL"
    )
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--split-dir", type=str, default=str(DEFAULT_SPLIT_DIR))
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(ABLATION_ORDER),
        help=(
            "Comma-separated subset of full,no_cdr,no_wavelet,no_strip,"
            "no_urban,unbounded_residual; full_repeat is an optional diagnostic."
        ),
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--train-per-class", type=int, default=100)
    parser.add_argument("--split-seed", type=int, default=20260718)
    parser.add_argument("--model-seed", type=int, default=20260818)
    parser.add_argument("--patch-size", type=int, default=13)
    parser.add_argument("--pca-dim", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--min-final-epochs", type=int, default=50)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--selection-folds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=4.0e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--regularizer-warmup", type=int, default=30)
    parser.add_argument("--branch-warmup-epochs", type=int, default=10)
    parser.add_argument("--branch-ramp-epochs", type=int, default=20)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--lidar-ch", type=int, default=24)
    parser.add_argument("--graph-ch", type=int, default=36)
    parser.add_argument("--urban-ch", type=int, default=28)
    parser.add_argument("--dropout", type=float, default=0.16)
    parser.add_argument("--drop-path", type=float, default=0.03)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--focus-boost", type=float, default=0.00)
    parser.add_argument("--urban-aux-w", type=float, default=0.04)
    parser.add_argument("--cdr-alpha-init", type=float, default=0.03)
    parser.add_argument("--cdr-alpha-max", type=float, default=0.25)
    parser.add_argument("--wavelet-alpha-init", type=float, default=0.03)
    parser.add_argument("--wavelet-alpha-max", type=float, default=0.20)
    parser.add_argument("--strip-alpha-init", type=float, default=0.03)
    parser.add_argument("--strip-alpha-max", type=float, default=0.20)
    parser.add_argument("--urban-mix-init", type=float, default=0.03)
    parser.add_argument("--urban-mix-max", type=float, default=0.20)
    parser.add_argument("--gate-penalty-w", type=float, default=5.0e-5)
    parser.add_argument("--gsd-m", type=float, default=1.0)
    parser.add_argument("--wavelet-supports-m", type=str, default="2,4,8,12")
    parser.add_argument("--strip-k", type=int, default=5)
    parser.add_argument("--hetero-loss-w", type=float, default=0.003)
    parser.add_argument("--hsi-noise-std", type=float, default=0.004)
    parser.add_argument("--pca-noise-std", type=float, default=0.004)
    parser.add_argument("--lidar-noise-std", type=float, default=0.004)
    parser.add_argument("--hsi-noise-prob", type=float, default=0.35)
    parser.add_argument("--lidar-noise-prob", type=float, default=0.20)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        help="Save checkpoints and full-scene maps; disabled by default for ablation.",
    )
    determinism = parser.add_mutually_exclusive_group()
    determinism.add_argument(
        "--strict-determinism",
        dest="strict_determinism",
        action="store_true",
        help="Require deterministic PyTorch algorithms; may reject unsupported CUDA kernels.",
    )
    determinism.add_argument(
        "--allow-nondeterministic",
        dest="strict_determinism",
        action="store_false",
    )
    parser.set_defaults(strict_determinism=False)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--quick-test", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    variants = parse_variants(args.variants)
    args.ablation_variant = "full"
    args.cdr_enabled = True
    args.wavelet_enabled = True
    args.strip_enabled = True
    args.urban_enabled = True
    args.bounded_residual = True
    if args.quick_test:
        args.runs = 1
        args.epochs = 2
        args.min_final_epochs = 1
        args.train_per_class = 10
        args.val_ratio = 0.20
        args.selection_folds = 1
        args.print_every = 1
        print("[QUICK TEST] runs=1, epochs=2, train_per_class=10")
    elif args.runs != 3:
        raise ValueError("--runs must be 3 for the fixed mean ± sample-std protocol")
    if args.branch_warmup_epochs < 0 or args.branch_ramp_epochs <= 0:
        raise ValueError("Branch warm-up must be non-negative and ramp must be positive")
    if args.patch_size < 3 or args.patch_size % 2 == 0:
        raise ValueError("--patch-size must be an odd integer >= 3")
    if not (0.0 < args.val_ratio < 0.5):
        raise ValueError("--val-ratio must be in (0, 0.5)")
    if args.train_per_class < 5:
        raise ValueError("--train-per-class must be at least 5")
    if args.selection_folds < 1:
        raise ValueError("--selection-folds must be at least 1")
    for name in (
        "cdr_alpha",
        "wavelet_alpha",
        "strip_alpha",
        "urban_mix",
    ):
        initial = float(getattr(args, f"{name}_init"))
        maximum = float(getattr(args, f"{name}_max"))
        if not (0.0 <= initial < maximum):
            raise ValueError(
                f"--{name.replace('_', '-')}-init must be in [0, "
                f"--{name.replace('_', '-')}-max)"
            )
    for name in ("hsi_noise_prob", "lidar_noise_prob"):
        value = float(getattr(args, name))
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.strict_determinism:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        print("[INFO] strict deterministic PyTorch algorithms enabled")
    if args.self_test:
        self_test(args)
        return

    device = select_device(args.device)
    print(f"[INFO] device={device}; torch={torch.__version__}; AMP={bool(args.amp and device.type == 'cuda')}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"[INFO] GPU={props.name}; memory={props.total_memory / 2**30:.2f} GiB")
    print("[INFO] main trunk = Houston-isomorphic no-center CDR-GWNet")
    print(f"[INFO] variants={variants}")
    print(
        f"[INFO] training jobs include {len(variants)} variants × {args.runs} runs "
        f"× ({args.selection_folds} selection folds + 1 final fit)"
    )
    print("[INFO] all variants share canonical split files and matched model seeds")
    print("[INFO] checkpoints/full-scene maps are disabled unless --save-artifacts is set")
    print("[INFO] test labels are reserved for final evaluation only")
    scene = load_muufl(args.data_root)
    validate_ablation_models(
        args,
        variants,
        hsi_channels=scene.hsi.shape[-1],
        pca_channels=min(
            args.pca_dim,
            scene.hsi.shape[-1],
            args.train_per_class * len(CLASS_NAMES) - 1,
        ),
        lidar_channels=scene.lidar.shape[-1],
        backward=False,
    )
    output_root = Path(args.output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    all_records: Dict[str, List[dict]] = {}
    start = time.time()
    for variant_index, variant in enumerate(variants, start=1):
        variant_args = configure_ablation(args, variant)
        variant_args.output_dir = str(output_root / variant)
        Path(variant_args.output_dir).mkdir(parents=True, exist_ok=True)
        config = ABLATION_CONFIGS[variant]
        print("\n" + "=" * 88)
        print(
            f"[VARIANT {variant_index}/{len(variants)}] "
            f"{variant}: {config['label']}"
        )
        print(f"[DISABLED/CHANGED] {config['changed_factor']}")
        print(
            "[ACTIVE] "
            f"CDR={variant_args.cdr_enabled}, "
            f"wavelet={variant_args.wavelet_enabled}, "
            f"strip={variant_args.strip_enabled}, "
            f"urban={variant_args.urban_enabled}, "
            f"bounded={variant_args.bounded_residual}"
        )
        records = [
            run_one(variant_args, scene, device, run_id)
            for run_id in range(1, variant_args.runs + 1)
        ]
        all_records[variant] = records
        summary = save_summary(
            Path(variant_args.output_dir),
            [record["metrics"] for record in records],
            method_label=f"MUUFL CDR-GWNet [{variant}]",
        )
        print(
            f"[{variant} SUMMARY] "
            f"OA={summary['OA_mean']:.4f} ± {summary['OA_std']:.4f} | "
            f"AA={summary['AA_mean']:.4f} ± {summary['AA_std']:.4f} | "
            f"Kappa={summary['Kappa_mean']:.4f} ± {summary['Kappa_std']:.4f}"
        )

    rows = save_ablation_comparison(output_root, all_records)
    print("\n" + "#" * 88)
    print("Final MUUFL ablation comparison (mean ± sample std)")
    for row in rows:
        drop = row["OA_drop_vs_full"]
        drop_text = "n/a" if drop is None else f"{drop:.4f}"
        print(
            f"{row['variant']:<20s} | "
            f"OA={row['OA_mean']:.4f} ± {row['OA_std']:.4f} | "
            f"AA={row['AA_mean']:.4f} ± {row['AA_std']:.4f} | "
            f"Kappa={row['Kappa_mean']:.4f} ± {row['Kappa_std']:.4f} | "
            f"OA drop={drop_text}"
        )
    print(f"[SAVED] comparison -> {output_root / 'comparison'}")
    print(f"[DONE] total runtime={(time.time() - start) / 60.0:.1f} min")


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        torch.multiprocessing.freeze_support()
    main()
