#!/usr/bin/env python3
"""Leakage-controlled recent baselines using official network implementations.

The official repositories are *not* vendored here.  This runner imports the
authors' network definitions from a checked-out repository, records the git
commit, and replaces only the experimental shell: fixed splits, train-only
preprocessing, fixed epoch count, and exactly one final test evaluation.

Implemented paper baselines
---------------------------
HLMamba (TGRS 2024): Dilingliao/IEEE_TGRS_2024_HLMamba
CHNet   (TGRS 2025): RSIP-NJUPT/CHNet

This distinction matters: these are retrained official architectures, not
numbers copied from papers and not approximate reimplementations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import random
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset


HERE = Path(__file__).resolve().parent

BASELINES: Dict[str, dict] = {
    "hlmamba": {
        "name": "HLMamba",
        "year": 2024,
        "venue": "IEEE Transactions on Geoscience and Remote Sensing",
        "paper_url": "https://ieeexplore.ieee.org/document/10679212/",
        "repo_url": "https://github.com/Dilingliao/IEEE_TGRS_2024_HLMamba.git",
        "repo_dir": "IEEE_TGRS_2024_HLMamba",
        "supported": ("h13", "muufl"),
    },
    "chnet": {
        "name": "CHNet",
        "year": 2025,
        "venue": "IEEE Transactions on Geoscience and Remote Sensing",
        "paper_url": "https://ieeexplore.ieee.org/document/10942399/",
        "repo_url": "https://github.com/RSIP-NJUPT/CHNet.git",
        "repo_dir": "CHNet",
        "supported": ("h13", "muufl"),
    },
}


@dataclass
class Scene:
    hsi: np.ndarray
    lidar: np.ndarray
    labels: np.ndarray
    fixed_train_mask: Optional[np.ndarray] = None
    fixed_test_mask: Optional[np.ndarray] = None


@dataclass
class Split:
    train_coords: np.ndarray
    train_labels: np.ndarray
    test_coords: np.ndarray
    test_labels: np.ndarray
    split_id: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _numeric_mat_array(path: Path, preferred: Sequence[str] = ()) -> np.ndarray:
    obj = sio.loadmat(path)
    for key in preferred:
        if key in obj and isinstance(obj[key], np.ndarray):
            return np.asarray(obj[key])
    candidates = [
        np.asarray(value) for key, value in obj.items()
        if not key.startswith("__") and isinstance(value, np.ndarray) and value.dtype != object
    ]
    if not candidates:
        raise KeyError(f"No numeric ndarray in {path}")
    return max(candidates, key=lambda value: value.size)


def _align_hwc(array: np.ndarray, spatial_shape: Tuple[int, int]) -> np.ndarray:
    value = np.asarray(array)
    if value.ndim == 2:
        if value.shape != spatial_shape:
            raise ValueError(f"Expected spatial shape {spatial_shape}, got {value.shape}")
        return value[..., None]
    if value.ndim != 3:
        raise ValueError(f"Expected a 2-D/3-D raster, got {value.shape}")
    for spectral_axis in range(3):
        moved = np.moveaxis(value, spectral_axis, -1)
        if moved.shape[:2] == spatial_shape:
            return np.ascontiguousarray(moved)
    raise ValueError(f"Cannot align {value.shape} to spatial shape {spatial_shape}")


def load_houston2013(data_root: Path) -> Scene:
    paths = {
        "hsi": data_root / "HSI.mat", "lidar": data_root / "LiDAR.mat",
        "gt": data_root / "gt.mat", "tr": data_root / "TRLabel.mat", "ts": data_root / "TSLabel.mat",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Houston2013 files: {missing}")
    gt = np.asarray(_numeric_mat_array(paths["gt"])).squeeze().astype(np.int16)
    tr = np.asarray(_numeric_mat_array(paths["tr"])).squeeze().astype(np.int16)
    ts = np.asarray(_numeric_mat_array(paths["ts"])).squeeze().astype(np.int16)
    hsi = _align_hwc(_numeric_mat_array(paths["hsi"]), gt.shape).astype(np.float32)
    lidar = _align_hwc(_numeric_mat_array(paths["lidar"]), gt.shape).astype(np.float32)
    return Scene(hsi=hsi, lidar=lidar, labels=gt, fixed_train_mask=tr, fixed_test_mask=ts)


def _find_muufl_mat(data_root: Path) -> Path:
    if data_root.is_file():
        return data_root
    target = "muufl_gulfport_campus_1_hsi_220_label.mat"
    direct = data_root / "MUUFLGulfportSceneLabels" / target
    if direct.is_file():
        return direct
    matches = list(data_root.rglob(target))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {target} below {data_root}; found {len(matches)}")
    return matches[0]


def _lidar_returns(value: object) -> List[dict]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [item for item in value.flat]
    raise TypeError(f"Unsupported MUUFL LiDAR representation: {type(value)!r}")


def load_muufl(data_root: Path) -> Scene:
    path = _find_muufl_mat(data_root)
    obj = sio.loadmat(path, simplify_cells=True)
    h = obj["hsi"]
    hsi = np.asarray(h["Data"], dtype=np.float32)
    labels = np.asarray(h["sceneLabels"]["labels"], dtype=np.int16)
    lidar_parts = []
    for ret in _lidar_returns(h["Lidar"]):
        z = np.asarray(ret["z"], dtype=np.float32)
        if z.ndim == 2:
            z = z[..., None]
        lidar_parts.append(z)
    lidar = np.concatenate(lidar_parts, axis=-1)
    if hsi.shape[:2] != labels.shape or lidar.shape[:2] != labels.shape:
        raise ValueError(f"MUUFL spatial mismatch: HSI={hsi.shape}, LiDAR={lidar.shape}, labels={labels.shape}")
    return Scene(hsi=hsi, lidar=lidar, labels=labels)


def fixed_mask_split(scene: Scene) -> Split:
    if scene.fixed_train_mask is None or scene.fixed_test_mask is None:
        raise ValueError("Fixed train/test masks are unavailable")
    tr = scene.fixed_train_mask
    ts = scene.fixed_test_mask
    train_coords = np.argwhere(tr > 0).astype(np.int32)
    test_coords = np.argwhere(ts > 0).astype(np.int32)
    train_labels = tr[tr > 0].astype(np.int64) - 1
    test_labels = ts[ts > 0].astype(np.int64) - 1
    return Split(train_coords, train_labels, test_coords, test_labels, "Houston2013_TRLabel_TSLabel")


def muufl_split(scene: Scene, run_id: int, split_seed: int, train_per_class: int) -> Split:
    seed = int(split_seed) + int(run_id) - 1
    rng = np.random.default_rng(seed)
    tr_coords: List[np.ndarray] = []
    te_coords: List[np.ndarray] = []
    tr_labels: List[np.ndarray] = []
    te_labels: List[np.ndarray] = []
    classes = sorted(int(v) for v in np.unique(scene.labels) if v > 0)
    for cls in classes:
        coords = np.argwhere(scene.labels == cls).astype(np.int32)
        if len(coords) <= train_per_class:
            raise ValueError(f"Class {cls} has only {len(coords)} pixels")
        order = rng.permutation(len(coords))
        tr, te = coords[order[:train_per_class]], coords[order[train_per_class:]]
        tr_coords.append(tr)
        te_coords.append(te)
        tr_labels.append(np.full(len(tr), cls - 1, dtype=np.int64))
        te_labels.append(np.full(len(te), cls - 1, dtype=np.int64))
    split = Split(
        np.concatenate(tr_coords), np.concatenate(tr_labels),
        np.concatenate(te_coords), np.concatenate(te_labels),
        f"MUUFL_seed{seed}_train{train_per_class}_per_class",
    )
    width = scene.labels.shape[1]
    tr_key = split.train_coords[:, 0].astype(np.int64) * width + split.train_coords[:, 1]
    te_key = split.test_coords[:, 0].astype(np.int64) * width + split.test_coords[:, 1]
    if np.intersect1d(tr_key, te_key).size:
        raise RuntimeError("MUUFL train/test overlap")
    return split


def _train_minmax(x: np.ndarray, coords: np.ndarray, clip: bool = True) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    rr, cc = coords[:, 0], coords[:, 1]
    train = arr[rr, cc].astype(np.float64)
    lo = train.min(axis=0)
    hi = train.max(axis=0)
    scale = hi - lo
    scale[scale < 1e-12] = 1.0
    out = (arr.astype(np.float64) - lo) / scale
    if clip:
        out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


def prepare_hlmamba(scene: Scene, split: Split) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Upstream HLMamba uses per-channel full-scene min/max in train_patch().
    # Here the same transform is fitted on training coordinates only.
    hsi = _train_minmax(scene.hsi.copy(), split.train_coords)
    lidar_raw = scene.lidar.astype(np.float32)
    lidar = _train_minmax(lidar_raw.copy(), split.train_coords)
    # Upstream: Data3 = sqrt(np.gradient(Data2)[0] ** 2), i.e. |d/dy|.
    grad_y = np.abs(np.gradient(lidar_raw, axis=0)).astype(np.float32)
    grad_y = _train_minmax(grad_y, split.train_coords)
    return hsi, lidar, grad_y


def prepare_chnet(scene: Scene, split: Split, pca_dim: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    rr, cc = split.train_coords[:, 0], split.train_coords[:, 1]
    hsi = scene.hsi.astype(np.float64)
    train_hsi = hsi[rr, cc]
    n_components = min(int(pca_dim), hsi.shape[-1], len(train_hsi) - 1)
    pca = PCA(n_components=n_components, whiten=True, svd_solver="full")
    pca.fit(train_hsi)
    transformed = pca.transform(hsi.reshape(-1, hsi.shape[-1])).reshape(*hsi.shape[:2], n_components)
    tr_pca = transformed[rr, cc]
    mu, sd = tr_pca.mean(axis=0), tr_pca.std(axis=0)
    sd[sd < 1e-8] = 1.0
    transformed = ((transformed - mu) / sd).astype(np.float32)

    # Official CHNet uses one LiDAR/DEM raster (Conv2d in_channels=1).
    lidar = scene.lidar[..., :1].astype(np.float64)
    tr_lidar = lidar[rr, cc]
    l_mu, l_sd = tr_lidar.mean(axis=0), tr_lidar.std(axis=0)
    l_sd[l_sd < 1e-8] = 1.0
    lidar = ((lidar - l_mu) / l_sd).astype(np.float32)
    return transformed, lidar


class HLMambaPatchDataset(Dataset):
    def __init__(
        self,
        hsi: np.ndarray,
        lidar: np.ndarray,
        gradient: np.ndarray,
        coords: np.ndarray,
        labels: np.ndarray,
        sizes: Sequence[int] = (8, 16, 24),
    ) -> None:
        self.coords = np.asarray(coords, dtype=np.int32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.sizes = tuple(int(v) for v in sizes)
        self.padded: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for size in self.sizes:
            p = size // 2
            pad = ((p, p), (p, p), (0, 0))
            self.padded.append(
                (
                    np.pad(hsi, pad, mode="symmetric"),
                    np.pad(lidar, pad, mode="symmetric"),
                    np.pad(gradient, pad, mode="symmetric"),
                )
            )

    def __len__(self) -> int:
        return len(self.coords)

    @staticmethod
    def _patch(value: np.ndarray, row: int, col: int, size: int) -> torch.Tensor:
        patch = np.ascontiguousarray(value[row:row + size, col:col + size].transpose(2, 0, 1))
        return torch.from_numpy(patch)

    def __getitem__(self, index: int):
        row, col = (int(v) for v in self.coords[index])
        tensors: List[torch.Tensor] = []
        for size, (hsi, lidar, gradient) in zip(self.sizes, self.padded):
            tensors.extend(
                [self._patch(hsi, row, col, size), self._patch(lidar, row, col, size), self._patch(gradient, row, col, size)]
            )
        return (*tensors, torch.tensor(self.labels[index], dtype=torch.long))


class CHNetPatchDataset(Dataset):
    def __init__(self, hsi: np.ndarray, lidar: np.ndarray, coords: np.ndarray, labels: np.ndarray, patch_size: int = 11):
        self.coords = np.asarray(coords, dtype=np.int32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.patch_size = int(patch_size)
        p = self.patch_size // 2
        pad = ((p, p), (p, p), (0, 0))
        self.hsi = np.pad(hsi, pad, mode="constant")
        self.lidar = np.pad(lidar, pad, mode="constant")

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int):
        row, col = (int(v) for v in self.coords[index])
        size = self.patch_size
        hsi = np.ascontiguousarray(self.hsi[row:row + size, col:col + size].transpose(2, 0, 1))
        lidar = np.ascontiguousarray(self.lidar[row:row + size, col:col + size].transpose(2, 0, 1))
        # Official CHNet rearranges 'b c h w y -> b (c h) w y'; c=1 here.
        return (
            torch.from_numpy(hsi).unsqueeze(0),
            torch.from_numpy(lidar),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def _purge_modules(names: Iterable[str]) -> None:
    for name in names:
        sys.modules.pop(name, None)


def build_hlmamba(repo: Path, hsi_channels: int, lidar_channels: int, num_classes: int) -> nn.Module:
    if not (repo / "HLMamba_Net.py").is_file():
        raise FileNotFoundError(f"HLMamba_Net.py not found in {repo}")
    sys.path.insert(0, str(repo))
    try:
        _purge_modules(["HLMamba_Net"])
        module = importlib.import_module("HLMamba_Net")
        return module.HLMamba(
            l1=hsi_channels, l2=lidar_channels, patch_size=8, num_patches=64,
            num_classes=num_classes, encoder_embed_dim=64, decoder_embed_dim=32,
            en_depth=3, en_heads=4, de_depth=1, de_heads=4, mlp_dim=8,
            dropout=0.1, emb_dropout=0.1,
        )
    finally:
        if sys.path and sys.path[0] == str(repo):
            sys.path.pop(0)


def build_chnet(repo: Path, pca_dim: int, patch_size: int, num_classes: int) -> nn.Module:
    if not (repo / "CHNet.py").is_file():
        raise FileNotFoundError(f"CHNet.py not found in {repo}")
    # CHNet.py imports `opt` from config.py, whose upstream class body also loads
    # dataset files from author-local absolute paths.  Supplying only the official
    # architecture hyperparameters avoids those path side effects without changing
    # CHNet/GCommon/GFusion/GMask/FHFL source code.
    fake_config = types.ModuleType("config")
    fake_config.opt = SimpleNamespace(
        pca_components=int(pca_dim), patch_size=int(patch_size), class_num=int(num_classes),
        RANK_ATOMS=1, NUM_CLUSTER=1024, BETA=0.001, topk=0.9, down_chennel=67,
    )
    sys.modules["config"] = fake_config
    module_names = ["CHNet", "GCommon", "GFusion", "GMask", "FHFL"]
    _purge_modules(module_names)
    sys.path.insert(0, str(repo))
    try:
        module = importlib.import_module("CHNet")
        return module.CHNet()
    finally:
        if sys.path and sys.path[0] == str(repo):
            sys.path.pop(0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, baseline: str, device: torch.device, num_classes: int) -> dict:
    model.eval()
    true_parts: List[np.ndarray] = []
    pred_parts: List[np.ndarray] = []
    for batch in loader:
        if baseline == "hlmamba":
            *inputs, labels = batch
            scores = model(*(value.to(device, non_blocking=True) for value in inputs))
        else:
            hsi, lidar, labels = batch
            scores = model(hsi.to(device, non_blocking=True), lidar.to(device, non_blocking=True))
        pred = scores.argmax(dim=1).cpu().numpy()
        true_parts.append(labels.numpy())
        pred_parts.append(pred)
    y_true = np.concatenate(true_parts).astype(np.int64)
    y_pred = np.concatenate(pred_parts).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    per_class = np.divide(np.diag(cm), cm.sum(axis=1), out=np.zeros(num_classes, dtype=float), where=cm.sum(axis=1) > 0)
    return {
        "OA": float((y_true == y_pred).mean()),
        "AA": float(per_class.mean()),
        "Kappa": float(cohen_kappa_score(y_true, y_pred, labels=np.arange(num_classes))),
        "per_class": per_class.tolist(),
        "confusion_matrix": cm.tolist(),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train_fixed(
    model: nn.Module,
    loader: DataLoader,
    baseline: str,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    scheduler_gamma: float = 0.9,
) -> None:
    model.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = None
    if baseline == "hlmamba":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 10), gamma=scheduler_gamma)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if baseline == "hlmamba":
                *inputs, labels = batch
                labels = labels.to(device, non_blocking=True)
                scores = model(*(value.to(device, non_blocking=True) for value in inputs))
            else:
                hsi, lidar, labels = batch
                labels = labels.to(device, non_blocking=True)
                scores = model(hsi.to(device, non_blocking=True), lidar.to(device, non_blocking=True))
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            seen += len(labels)
        if scheduler is not None:
            scheduler.step()
        if epoch == 1 or epoch == epochs or epoch % 10 == 0:
            print(f"[TRAIN] epoch={epoch:04d}/{epochs} loss={loss_sum / max(1, seen):.6f}")


def _git_commit(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def ensure_repo(key: str, repo_root: Path, clone_missing: bool) -> Path:
    meta = BASELINES[key]
    repo = repo_root / meta["repo_dir"]
    if repo.is_dir():
        return repo.resolve()
    if not clone_missing:
        raise FileNotFoundError(
            f"Missing {meta['name']} repository: {repo}. Use --clone-missing or clone {meta['repo_url']} manually."
        )
    repo_root.mkdir(parents=True, exist_ok=True)
    print(f"[CLONE] {meta['repo_url']} -> {repo}")
    subprocess.run(["git", "clone", "--depth", "1", meta["repo_url"], str(repo)], check=True)
    return repo.resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_run(out: Path, metrics: Mapping[str, object], manifest: Mapping[str, object], model: nn.Module, save_checkpoint: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in metrics.items() if key not in {"y_true", "y_pred"}}
    (out / "run_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "experiment_manifest.json").write_text(json.dumps(dict(manifest), indent=2), encoding="utf-8")
    np.save(out / "test_predictions.npy", np.asarray(metrics["y_pred"], dtype=np.int64))
    if save_checkpoint:
        torch.save({"model_state_dict": model.state_dict(), "manifest": dict(manifest)}, out / "final_checkpoint.pt")


def _save_summary(out: Path, run_metrics: Sequence[Mapping[str, object]], baseline_name: str, dataset: str) -> None:
    summary_dir = out / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"method": baseline_name, "dataset": dataset, "runs": len(run_metrics)}
    for name in ("OA", "AA", "Kappa"):
        values = np.asarray([float(item[name]) for item in run_metrics], dtype=np.float64)
        result[f"{name}_mean"] = float(values.mean())
        result[f"{name}_std"] = float(values.std(ddof=1 if len(values) > 1 else 0))
    (summary_dir / "summary_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (summary_dir / "summary_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "dataset", "OA_mean", "OA_std", "AA_mean", "AA_std", "Kappa_mean", "Kappa_std"])
        writer.writerow([
            baseline_name, dataset, result["OA_mean"], result["OA_std"], result["AA_mean"], result["AA_std"],
            result["Kappa_mean"], result["Kappa_std"],
        ])
    print(
        f"[SUMMARY] {baseline_name} {dataset}: OA={result['OA_mean']:.4f}±{result['OA_std']:.4f}, "
        f"AA={result['AA_mean']:.4f}±{result['AA_std']:.4f}, "
        f"Kappa={result['Kappa_mean']:.4f}±{result['Kappa_std']:.4f}"
    )


def collect_baseline_summaries(output_root: Path, dataset: str) -> None:
    rows: List[dict] = []
    for key, meta in BASELINES.items():
        path = output_root / key / dataset / "summary" / "summary_metrics.json"
        if not path.is_file():
            continue
        item = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "method": meta["name"], "year": meta["year"],
                "OA_mean": item["OA_mean"], "OA_std": item["OA_std"],
                "AA_mean": item["AA_mean"], "AA_std": item["AA_std"],
                "Kappa_mean": item["Kappa_mean"], "Kappa_std": item["Kappa_std"],
            }
        )
    if not rows:
        return
    table_dir = output_root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    fields = ["method", "year", "OA_mean", "OA_std", "AA_mean", "AA_std", "Kappa_mean", "Kappa_std"]
    with (table_dir / f"recent_baselines_{dataset}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tex = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Recent official-architecture baselines retrained under the common leakage-controlled protocol.}",
        rf"\label{{tab:recent_{dataset}}}", r"\begin{tabular}{lcccc}", r"\hline",
        r"Method & Year & OA & AA & $\kappa$ \\", r"\hline",
    ]
    for row in rows:
        tex.append(
            f"{row['method']} & {row['year']} & {row['OA_mean']:.4f} $\\pm$ {row['OA_std']:.4f} & "
            f"{row['AA_mean']:.4f} $\\pm$ {row['AA_std']:.4f} & "
            f"{row['Kappa_mean']:.4f} $\\pm$ {row['Kappa_std']:.4f} \\\\"
        )
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (table_dir / f"recent_baselines_{dataset}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[SAVED] recent-baseline table -> {table_dir}")


def run_one_baseline(args: argparse.Namespace, key: str, scene: Scene, repo: Path) -> None:
    meta = BASELINES[key]
    if args.dataset not in meta["supported"]:
        raise ValueError(f"{meta['name']} adapter does not support {args.dataset}")
    output_root = Path(args.output_root).expanduser().resolve() / key / args.dataset
    commit = _git_commit(repo)
    run_metrics: List[Mapping[str, object]] = []
    num_classes = int(max(int(v) for v in np.unique(scene.labels)))
    default_epochs = 500 if key == "hlmamba" and args.dataset == "h13" else 200 if key == "hlmamba" else 100
    epochs = int(args.epochs) if args.epochs is not None else default_epochs
    default_lr = 5e-4 if key == "hlmamba" else 3e-4
    lr = float(args.lr) if args.lr is not None else default_lr
    weight_decay = 0.0

    for run_id in range(1, 4):
        if args.dataset == "h13":
            split = fixed_mask_split(scene)
            model_seed = int(args.seed) + run_id - 1
        else:
            split = muufl_split(scene, run_id, args.muufl_split_seed, args.muufl_train_per_class)
            model_seed = int(args.muufl_model_seed) + 10000 + run_id - 1
        set_seed(model_seed)
        run_dir = output_root / f"run_{run_id:02d}"
        metrics_path = run_dir / "run_metrics.json"
        if metrics_path.is_file() and not args.force:
            print(f"[SKIP] {metrics_path}")
            run_metrics.append(json.loads(metrics_path.read_text(encoding="utf-8")))
            continue

        print(f"\n[BASELINE] {meta['name']} | dataset={args.dataset} | run={run_id}/3 | split={split.split_id}")
        if key == "hlmamba":
            hsi, lidar, grad = prepare_hlmamba(scene, split)
            train_ds = HLMambaPatchDataset(hsi, lidar, grad, split.train_coords, split.train_labels)
            test_ds = HLMambaPatchDataset(hsi, lidar, grad, split.test_coords, split.test_labels)
            model = build_hlmamba(repo, hsi.shape[-1], lidar.shape[-1], num_classes)
            preprocessing = "HLMamba per-channel min/max fitted on training pixels only; symmetric multiscale patches."
        else:
            pca_hsi, lidar = prepare_chnet(scene, split, pca_dim=30)
            train_ds = CHNetPatchDataset(pca_hsi, lidar, split.train_coords, split.train_labels, patch_size=11)
            test_ds = CHNetPatchDataset(pca_hsi, lidar, split.test_coords, split.test_labels, patch_size=11)
            model = build_chnet(repo, pca_hsi.shape[-1], 11, num_classes)
            preprocessing = "CHNet PCA(whiten=True) and standardization fitted on training pixels only; one LiDAR channel as in official architecture."

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(model_seed),
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        if key == "chnet" and device.type != "cuda":
            raise RuntimeError(
                "The official CHNet FHFL.py hard-codes its shrinkage tensor device to CUDA. "
                "Run CHNet on a CUDA device so the official architecture source remains unmodified."
            )
        train_fixed(model, train_loader, key, device, epochs, lr, weight_decay)
        # Deliberately the first and only access to test labels in model execution.
        metrics = evaluate(model, test_loader, key, device, num_classes)
        print(f"[FINAL TEST ONCE] OA={metrics['OA']:.4f} AA={metrics['AA']:.4f} Kappa={metrics['Kappa']:.4f}")
        manifest = {
            "method": meta["name"], "year": meta["year"], "venue": meta["venue"],
            "paper_url": meta["paper_url"], "official_repo": meta["repo_url"], "official_repo_commit": commit,
            "adapter": "official architecture retrained under leakage-controlled common protocol",
            "dataset": args.dataset, "split": split.split_id, "train_count": int(len(split.train_coords)),
            "test_count": int(len(split.test_coords)), "model_seed": model_seed,
            "epochs": epochs, "batch_size": args.batch_size, "learning_rate": lr,
            "preprocessing": preprocessing,
            "selection_rule": "fixed epoch count; no validation/test checkpoint selection; test evaluated once after training",
            "runner_sha256": _sha256_file(Path(__file__).resolve()),
        }
        _save_run(run_dir, metrics, manifest, model, args.save_checkpoint)
        run_metrics.append(metrics)
        del model, train_loader, test_loader, train_ds, test_ds
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _save_summary(output_root, run_metrics, meta["name"], args.dataset)


def self_test() -> None:
    rng = np.random.default_rng(7)
    hsi = rng.normal(size=(20, 24, 10)).astype(np.float32)
    lidar = rng.normal(size=(20, 24, 2)).astype(np.float32)
    labels = np.zeros((20, 24), dtype=np.int16)
    labels[2:18, 2:22] = (np.arange(16 * 20).reshape(16, 20) % 3) + 1
    scene = Scene(hsi, lidar, labels)
    split = muufl_split(scene, 1, 11, 5)
    h, l, g = prepare_hlmamba(scene, split)
    hl = HLMambaPatchDataset(h, l, g, split.train_coords, split.train_labels)
    item = hl[0]
    assert [tuple(x.shape[-2:]) for x in item[:-1]] == [(8, 8)] * 3 + [(16, 16)] * 3 + [(24, 24)] * 3
    p, l1 = prepare_chnet(scene, split, pca_dim=4)
    ch = CHNetPatchDataset(p, l1, split.train_coords, split.train_labels, patch_size=11)
    hsi_item, lidar_item, _ = ch[0]
    assert hsi_item.ndim == 4 and hsi_item.shape[-2:] == (11, 11)
    assert lidar_item.shape == (1, 11, 11)
    print("[SELF-TEST PASS] split logic and lazy patch tensors are valid")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recent official-architecture baseline runner")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--baseline", choices=["hlmamba", "chnet", "all"], default="all")
    parser.add_argument("--dataset", choices=["h13", "muufl"], default="h13")
    parser.add_argument("--data-root")
    parser.add_argument("--repo-root", default=str(HERE / "external_baselines"))
    parser.add_argument("--clone-missing", action="store_true")
    parser.add_argument("--output-root", default=str(HERE / "results" / "recent_baselines"))
    parser.add_argument("--epochs", type=int, help="Override official fixed epoch count")
    parser.add_argument("--lr", type=float, help="Override baseline learning rate")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1, help="Houston2013 run-1 model seed")
    parser.add_argument("--muufl-split-seed", type=int, default=20260718)
    parser.add_argument("--muufl-model-seed", type=int, default=20260818)
    parser.add_argument("--muufl-train-per-class", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.self_test:
        self_test()
        return
    if not args.data_root:
        raise ValueError("--data-root is required unless --self-test is used")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    data_root = Path(args.data_root).expanduser().resolve()
    scene = load_houston2013(data_root) if args.dataset == "h13" else load_muufl(data_root)
    selected = ["hlmamba", "chnet"] if args.baseline == "all" else [args.baseline]
    repo_root = Path(args.repo_root).expanduser().resolve()
    for key in selected:
        repo = ensure_repo(key, repo_root, args.clone_missing)
        run_one_baseline(args, key, scene, repo)
    collect_baseline_summaries(Path(args.output_root).expanduser().resolve(), args.dataset)


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        torch.multiprocessing.freeze_support()
    main()
