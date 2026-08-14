#!/usr/bin/env python3
"""JSTARS minimal completion runner for GlobalGate CDR-GWNet.

Purpose
-------
Run the *minimum additional experiments* needed for the JSTARS revision route:

1. Aggregate the already-completed learned global gates on Houston 2013,
   Houston 2018 and MUUFL (no retraining).
2. Compare Houston 2018 ``provided`` and ``canonical_1m`` protocols.
3. Run a compact three-factor sensitivity study on Houston 2018 canonical_1m.
4. Export CSV/Markdown/LaTeX tables and a manuscript-ready results digest.

This file is intentionally configured by the constants below.  You can open it
in PyCharm and press Run; no command-line arguments are required.

Important scientific contract
-----------------------------
* The frozen Houston 2018 GlobalGate program remains the training/evaluation
  implementation.  This file only orchestrates it and aggregates outputs.
* Every formal point uses exactly three runs because the core program enforces
  ``--runs 3``.
* Test labels are never used for preprocessing, epoch selection, or tuning.
* Sensitivity is one-factor-at-a-time (OFAT).  The shared default point is not
  rerun, which reduces the study to seven unique configurations.
* In a manuscript, call ``canonical_1m`` a "1-m representative-cell protocol"
  unless you have a citation proving it is an official/canonical community
  split.  The name ``canonical_1m`` here is a code identifier.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


# =============================================================================
# 0. USER CONFIGURATION -- normally this is the only section you edit
# =============================================================================

# Your project layout shown in the earlier screenshot.
PROJECT_ROOT = Path(r"E:\pythonproject7")

# Raw Houston 2018 directory.  It must contain:
# houston_hsi.mat (or houston_hsi.zip), houston_lidar.mat, houston_gt.mat,
# houston_index.mat.  This matches the default path in your Houston2018 code.
HOUSTON2018_DATA_ROOT = Path(r"E:\PythonProject1\Houston2018")

# Existing formal GlobalGate results.  These are used only for the learned-gate
# table (and, when scientifically valid, the existing H18 provided result).
H13_RESULT_ROOT = PROJECT_ROOT / "houston2013_globalgate_cdr_gwnet_runs"
H18_RESULT_ROOT = PROJECT_ROOT / "houston2018_globalgate_cdr_gwnet_runs"
MUUFL_RESULT_ROOT = PROJECT_ROOT / "muufl_globalgate_cdr_gwnet_runs"

# If this script is saved inside TGRS_Experiment_Completion_Kit, this default is
# correct.  _locate_h18_core() also searches several nearby locations.
KIT_ROOT = PROJECT_ROOT / "TGRS_Experiment_Completion_Kit"
H18_CORE_OVERRIDE: Optional[Path] = None

# All new outputs go here. Existing completed configurations are skipped, so a
# stopped run can simply be started again.
OUTPUT_ROOT = KIT_ROOT / "results" / "JSTARS_minimal_completion"

# Real training is ON. Set to False only if you first want to inspect the plan.
EXECUTE_TRAINING = True

# Publication-safe default: reuse the existing H18 provided result only if its
# manifest explicitly says protocol=provided and runs=3.  Set False to force a
# fresh provided run with exactly the same current core program as canonical_1m.
REUSE_VALID_EXISTING_H18_PROVIDED = True

# Never overwrite completed result folders by default.
FORCE_RERUN_COMPLETED = False

# Leave empty to preserve the paper/core defaults.  If your 4-GB GPU OOMs, you
# may use ("--batch-size", "8", "--eval-batch-size", "16"), BUT then set
# REUSE_VALID_EXISTING_H18_PROVIDED=False so both protocol arms use the same
# optimization configuration. Batch size is part of the experimental protocol.
H18_COMMON_OVERRIDES: Tuple[str, ...] = ()

# Compact OFAT sensitivity. Default levels are shared across all three factors,
# so these produce 1 reference + 2 + 2 + 2 = 7 unique configurations.
GATE_PENALTY_LEVELS = (0.0, 5.0e-5, 1.0e-4)
RESIDUAL_CAP_SCALES = (0.75, 1.00, 1.25)
WAVELET_SUPPORT_SCALES = (0.50, 0.75, 1.00)

# Frozen Houston2018 model defaults used to construct sensitivity overrides.
DEFAULT_GATE_PENALTY = 5.0e-5
DEFAULT_CAPS = {
    "--cdr-residual-max": 0.25,
    "--wavelet-residual-max": 0.20,
    "--strip-residual-max": 0.20,
    "--urban-mix-max": 0.20,
}
DEFAULT_SUPPORTS_M = (1.0, 2.0, 4.0, 6.0)

# =============================================================================
# End user configuration
# =============================================================================


SUMMARY_REL = Path("summary") / "summary_metrics.json"
H13_GATE_REL = Path("summary") / "learned_global_gates.csv"
H18_GATE_REL = Path("summary") / "learned_global_gates.csv"
MUUFL_GATE_REL = Path("learned_global_gates.csv")


def _banner(text: str) -> None:
    print("\n" + "=" * 79)
    print(text)
    print("=" * 79)


def _fmt_num(x: float) -> str:
    if math.isclose(x, round(x), rel_tol=0.0, abs_tol=1e-12):
        return str(int(round(x)))
    return f"{x:.8g}"


def _fmt_metric(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def _latex_escape(value: object) -> str:
    out = str(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
    ):
        out = out.replace(old, new)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _read_json(path: Path) -> Mapping[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(root: Path) -> Mapping[str, object]:
    return _read_json(root / SUMMARY_REL)


def _summary_exists(root: Path) -> bool:
    return (root / SUMMARY_REL).is_file()


def _metric(summary: Mapping[str, object], name: str) -> Tuple[float, float]:
    return float(summary[f"{name}_mean"]), float(summary[f"{name}_std"])


def _locate_h18_core() -> Path:
    candidates: List[Path] = []
    if H18_CORE_OVERRIDE is not None:
        candidates.append(Path(H18_CORE_OVERRIDE))
    here = Path(__file__).resolve().parent
    candidates += [
        here / "core" / "houston2018_globalgate.py",
        here / "TGRS_Experiment_Completion_Kit" / "core" / "houston2018_globalgate.py",
        KIT_ROOT / "core" / "houston2018_globalgate.py",
        here / "houston2018_globalgate_cdr_gwnet_single(2).py",
        PROJECT_ROOT / "houston2018_globalgate_cdr_gwnet_single(2).py",
    ]
    seen = set()
    for item in candidates:
        key = str(item)
        if key in seen:
            continue
        seen.add(key)
        if item.is_file():
            return item.resolve()
    joined = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Cannot find the frozen Houston2018 GlobalGate training program.\n"
        "Checked:\n  - " + joined + "\n"
        "Set H18_CORE_OVERRIDE at the top of this file to the correct .py path."
    )


def _validate_h18_data_root(root: Path) -> None:
    required = ["houston_lidar.mat", "houston_gt.mat", "houston_index.mat"]
    missing = [name for name in required if not (root / name).is_file()]
    if not ((root / "houston_hsi.mat").is_file() or (root / "houston_hsi.zip").is_file()):
        missing.append("houston_hsi.mat (or houston_hsi.zip)")
    if missing:
        raise FileNotFoundError(
            f"Houston2018 raw-data path is not ready: {root}\n"
            f"Missing: {', '.join(missing)}\n"
            "Edit HOUSTON2018_DATA_ROOT at the top of this file."
        )


def _run_logged(cmd: Sequence[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    printable = subprocess.list2cmdline(list(cmd)) if os.name == "nt" else " ".join(map(str, cmd))
    print(f"[RUN] {printable}")
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"Experiment exited with code {code}. See {log_path}")


def _base_h18_command(core: Path, out: Path, protocol: str) -> List[str]:
    cmd = [
        sys.executable,
        str(core),
        "--data-root", str(HOUSTON2018_DATA_ROOT),
        "--output-dir", str(out),
        "--protocol", protocol,
        "--runs", "3",
        "--no-save-artifacts",
        "--skip-all-labeled-map",
    ]
    cmd += list(H18_COMMON_OVERRIDES)
    return cmd


def _run_if_needed(cmd: Sequence[str], out: Path) -> None:
    if _summary_exists(out) and not FORCE_RERUN_COMPLETED:
        print(f"[SKIP completed] {out}")
        return
    if not EXECUTE_TRAINING:
        printable = subprocess.list2cmdline(list(cmd)) if os.name == "nt" else " ".join(cmd)
        print(f"[PLAN] {printable}")
        return
    _run_logged(cmd, out / "orchestrator.log")


def _manifest_is_valid_provided(root: Path) -> bool:
    """Conservatively decide whether an existing H18 result can be reused."""
    summary_path = root / SUMMARY_REL
    manifest_path = root / "experiment_manifest.json"
    if not (summary_path.is_file() and manifest_path.is_file()):
        return False
    try:
        manifest = _read_json(manifest_path)
        args = manifest.get("arguments", {})
        if not isinstance(args, dict):
            return False
        return str(args.get("protocol", "")).lower() == "provided" and int(args.get("runs", -1)) == 3
    except Exception:
        return False


# -----------------------------------------------------------------------------
# 1. Learned global gate table (existing results; no retraining)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class GateSource:
    dataset: str
    root: Path
    gate_rel: Path


def build_gate_table(out_dir: Path) -> List[dict]:
    _banner("STEP 1/4  Learned global-gate table (no retraining)")
    sources = [
        GateSource("Houston2013", H13_RESULT_ROOT, H13_GATE_REL),
        GateSource("Houston2018", H18_RESULT_ROOT, H18_GATE_REL),
        GateSource("MUUFL", MUUFL_RESULT_ROOT, MUUFL_GATE_REL),
    ]
    rows: List[dict] = []
    missing: List[Path] = []
    for source in sources:
        path = source.root / source.gate_rel
        if not path.is_file():
            # Be tolerant of MUUFL/Houston layouts that place the CSV one level differently.
            alternatives = [source.root / "learned_global_gates.csv", source.root / H18_GATE_REL]
            path = next((p for p in alternatives if p.is_file()), path)
        if not path.is_file():
            missing.append(path)
            continue

        grouped: Dict[str, List[Tuple[float, float]]] = {}
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {"component", "global_gate", "effective_strength"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError(f"Gate CSV has wrong columns: {path}; got {reader.fieldnames}")
            for item in reader:
                component = str(item["component"]).strip()
                grouped.setdefault(component, []).append(
                    (float(item["global_gate"]), float(item["effective_strength"]))
                )

        for component, values in grouped.items():
            gates = [x[0] for x in values]
            strengths = [x[1] for x in values]
            if len(values) != 3:
                print(f"[WARNING] {source.dataset}/{component}: expected 3 runs, found {len(values)}")
            rows.append({
                "dataset": source.dataset,
                "component": component,
                "n_runs": len(values),
                "global_gate_mean": statistics.fmean(gates),
                "global_gate_sample_std": statistics.stdev(gates) if len(gates) > 1 else 0.0,
                "effective_strength_mean": statistics.fmean(strengths),
                "effective_strength_sample_std": statistics.stdev(strengths) if len(strengths) > 1 else 0.0,
                "source_csv": str(path.resolve()),
            })

    if missing:
        text = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "Gate table requires all three completed result roots. Missing:\n  - " + text +
            "\nEdit H13_RESULT_ROOT/H18_RESULT_ROOT/MUUFL_RESULT_ROOT at the top of this file."
        )

    fields = [
        "dataset", "component", "n_runs", "global_gate_mean", "global_gate_sample_std",
        "effective_strength_mean", "effective_strength_sample_std", "source_csv",
    ]
    _write_csv(out_dir / "gate_values_long.csv", fields, rows)

    md = [
        "| Dataset | Component | Gate activity (mean ± s.d.) | Effective strength (mean ± s.d.) |",
        "|---|---|---:|---:|",
    ]
    for row in rows:
        md.append(
            f"| {row['dataset']} | {row['component']} | "
            f"{_fmt_metric(row['global_gate_mean'], row['global_gate_sample_std'])} | "
            f"{_fmt_metric(row['effective_strength_mean'], row['effective_strength_sample_std'])} |"
        )
    (out_dir / "gate_values_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Learned dataset-level gate activities and effective residual strengths over three runs.}",
        r"\label{tab:learned_gates}", r"\begin{tabular}{llcc}", r"\hline",
        r"Dataset & Component & Gate activity & Effective strength \\", r"\hline",
    ]
    for row in rows:
        tex.append(
            f"{_latex_escape(row['dataset'])} & {_latex_escape(row['component'])} & "
            f"{row['global_gate_mean']:.4f} $\\pm$ {row['global_gate_sample_std']:.4f} & "
            f"{row['effective_strength_mean']:.4f} $\\pm$ {row['effective_strength_sample_std']:.4f} \\\\"
        )
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (out_dir / "gate_values_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[OK] Gate table -> {out_dir}")
    return rows


# -----------------------------------------------------------------------------
# 2. Houston2018 provided vs canonical_1m / 1-m representative-cell protocol
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class ProtocolRoots:
    provided: Path
    canonical: Path
    provided_reused: bool


def run_protocol_comparison(core: Path, protocol_root: Path) -> ProtocolRoots:
    _banner("STEP 2/4  Houston2018 provided vs 1-m representative-cell protocol")
    protocol_root.mkdir(parents=True, exist_ok=True)

    can_root = protocol_root / "canonical_1m"
    can_cmd = _base_h18_command(core, can_root, "canonical_1m")
    _run_if_needed(can_cmd, can_root)

    reuse = REUSE_VALID_EXISTING_H18_PROVIDED and _manifest_is_valid_provided(H18_RESULT_ROOT)
    if H18_COMMON_OVERRIDES:
        # Existing result may have a different batch/optimization protocol.
        reuse = False
        print("[INFO] H18_COMMON_OVERRIDES is non-empty; existing provided result will not be reused.")

    if reuse:
        provided_root = H18_RESULT_ROOT
        print(f"[REUSE] validated existing H18 provided result: {provided_root}")
    else:
        provided_root = protocol_root / "provided"
        provided_cmd = _base_h18_command(core, provided_root, "provided")
        _run_if_needed(provided_cmd, provided_root)

    if EXECUTE_TRAINING:
        if not _summary_exists(can_root):
            raise RuntimeError(f"canonical_1m finished without summary: {can_root}")
        if not _summary_exists(provided_root):
            raise RuntimeError(f"provided protocol has no summary: {provided_root}")

    roots = ProtocolRoots(provided=provided_root, canonical=can_root, provided_reused=reuse)
    collect_protocol_comparison(roots, protocol_root)
    return roots


def _protocol_row(code_name: str, label: str, root: Path) -> dict:
    summary = _summary(root)
    manifest_path = root / "experiment_manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    oa = _metric(summary, "OA")
    aa = _metric(summary, "AA")
    kp = _metric(summary, "Kappa")
    return {
        "protocol_code": code_name,
        "protocol_label": label,
        "train_label_count": manifest.get("train_label_count", ""),
        "test_label_count": manifest.get("test_label_count", ""),
        "OA_mean": oa[0], "OA_std": oa[1],
        "AA_mean": aa[0], "AA_std": aa[1],
        "Kappa_mean": kp[0], "Kappa_std": kp[1],
        "result_root": str(root.resolve()),
    }


def collect_protocol_comparison(roots: ProtocolRoots, out_dir: Path) -> List[dict]:
    if not (_summary_exists(roots.provided) and _summary_exists(roots.canonical)):
        print("[COLLECT deferred] Protocol summaries do not exist yet (EXECUTE_TRAINING=False).")
        return []
    rows = [
        _protocol_row("provided", "Provided split", roots.provided),
        _protocol_row("canonical_1m", "1-m representative-cell", roots.canonical),
    ]
    fields = [
        "protocol_code", "protocol_label", "train_label_count", "test_label_count",
        "OA_mean", "OA_std", "AA_mean", "AA_std", "Kappa_mean", "Kappa_std", "result_root",
    ]
    _write_csv(out_dir / "canonical1m_comparison.csv", fields, rows)
    md = [
        "| Houston2018 protocol | Train | Test | OA | AA | Kappa |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md.append(
            f"| {row['protocol_label']} | {row['train_label_count']} | {row['test_label_count']} | "
            f"{_fmt_metric(row['OA_mean'], row['OA_std'])} | "
            f"{_fmt_metric(row['AA_mean'], row['AA_std'])} | "
            f"{_fmt_metric(row['Kappa_mean'], row['Kappa_std'])} |"
        )
    (out_dir / "canonical1m_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Houston 2018 split-protocol sensitivity (mean $\pm$ sample standard deviation over three runs).}",
        r"\label{tab:h18_protocol}", r"\begin{tabular}{lrrccc}", r"\hline",
        r"Protocol & Train & Test & OA & AA & $\kappa$ \\", r"\hline",
    ]
    for row in rows:
        tex.append(
            f"{_latex_escape(row['protocol_label'])} & {row['train_label_count']} & {row['test_label_count']} & "
            f"{row['OA_mean']:.4f} $\\pm$ {row['OA_std']:.4f} & "
            f"{row['AA_mean']:.4f} $\\pm$ {row['AA_std']:.4f} & "
            f"{row['Kappa_mean']:.4f} $\\pm$ {row['Kappa_std']:.4f} \\\\"
        )
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (out_dir / "canonical1m_comparison.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[OK] Protocol table -> {out_dir}")
    return rows


# -----------------------------------------------------------------------------
# 3. Compact sensitivity on Houston2018 canonical_1m
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class SensitivityPoint:
    factor: str
    value: float
    tag: str
    extra_args: Tuple[str, ...]


def _sensitivity_points() -> List[SensitivityPoint]:
    points: List[SensitivityPoint] = []
    for value in GATE_PENALTY_LEVELS:
        if math.isclose(value, DEFAULT_GATE_PENALTY, rel_tol=0.0, abs_tol=1e-12):
            continue
        points.append(SensitivityPoint(
            "gate_penalty_w", value, f"gate_{value:.0e}",
            ("--gate-penalty-w", _fmt_num(value)),
        ))
    for scale in RESIDUAL_CAP_SCALES:
        if math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
            continue
        args: List[str] = []
        for name, base in DEFAULT_CAPS.items():
            args += [name, _fmt_num(base * scale)]
        points.append(SensitivityPoint(
            "residual_cap_scale", scale, f"cap_{scale:.2f}", tuple(args)
        ))
    for scale in WAVELET_SUPPORT_SCALES:
        if math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
            continue
        supports = ",".join(_fmt_num(x * scale) for x in DEFAULT_SUPPORTS_M)
        points.append(SensitivityPoint(
            "wavelet_support_scale", scale, f"support_{scale:.2f}",
            ("--wavelet-supports-m", supports),
        ))
    return points


def run_compact_sensitivity(core: Path, canonical_root: Path, sens_root: Path) -> List[dict]:
    _banner("STEP 3/4  Compact 3-factor sensitivity on Houston2018 canonical_1m")
    if EXECUTE_TRAINING and not _summary_exists(canonical_root):
        raise FileNotFoundError(
            f"The shared reference point is missing: {canonical_root}. "
            "Run the canonical_1m protocol first."
        )
    points = _sensitivity_points()
    print(
        f"[INFO] 1 shared reference + {len(points)} non-default configurations = "
        f"{1 + len(points)} unique configurations; 3 runs/configuration."
    )
    for point in points:
        out = sens_root / point.factor / point.tag
        cmd = _base_h18_command(core, out, "canonical_1m") + list(point.extra_args)
        _run_if_needed(cmd, out)
    return collect_sensitivity(canonical_root, sens_root, points)


def collect_sensitivity(canonical_root: Path, sens_root: Path, points: Sequence[SensitivityPoint]) -> List[dict]:
    rows: List[dict] = []
    factor_defaults = {
        "gate_penalty_w": DEFAULT_GATE_PENALTY,
        "residual_cap_scale": 1.0,
        "wavelet_support_scale": 1.0,
    }
    if _summary_exists(canonical_root):
        ref = _summary(canonical_root)
        for factor, value in factor_defaults.items():
            oa, aa, kp = _metric(ref, "OA"), _metric(ref, "AA"), _metric(ref, "Kappa")
            rows.append({
                "factor": factor, "value": value, "is_reference": 1,
                "OA_mean": oa[0], "OA_std": oa[1],
                "AA_mean": aa[0], "AA_std": aa[1],
                "Kappa_mean": kp[0], "Kappa_std": kp[1],
                "result_root": str(canonical_root.resolve()),
            })
    for point in points:
        root = sens_root / point.factor / point.tag
        if not _summary_exists(root):
            continue
        summary = _summary(root)
        oa, aa, kp = _metric(summary, "OA"), _metric(summary, "AA"), _metric(summary, "Kappa")
        rows.append({
            "factor": point.factor, "value": point.value, "is_reference": 0,
            "OA_mean": oa[0], "OA_std": oa[1],
            "AA_mean": aa[0], "AA_std": aa[1],
            "Kappa_mean": kp[0], "Kappa_std": kp[1],
            "result_root": str(root.resolve()),
        })
    rows.sort(key=lambda r: (str(r["factor"]), float(r["value"])))
    if not rows:
        print("[COLLECT deferred] Sensitivity summaries do not exist yet.")
        return []

    fields = [
        "factor", "value", "is_reference", "OA_mean", "OA_std", "AA_mean", "AA_std",
        "Kappa_mean", "Kappa_std", "result_root",
    ]
    _write_csv(sens_root / "sensitivity_summary.csv", fields, rows)
    md = [
        "| Factor | Value | Ref. | OA | AA | Kappa |",
        "|---|---:|:---:|---:|---:|---:|",
    ]
    for row in rows:
        md.append(
            f"| {row['factor']} | {_fmt_num(float(row['value']))} | "
            f"{'yes' if row['is_reference'] else ''} | "
            f"{_fmt_metric(row['OA_mean'], row['OA_std'])} | "
            f"{_fmt_metric(row['AA_mean'], row['AA_std'])} | "
            f"{_fmt_metric(row['Kappa_mean'], row['Kappa_std'])} |"
        )
    (sens_root / "sensitivity_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    factor_labels = {
        "gate_penalty_w": r"Gate penalty $\lambda_g$",
        "residual_cap_scale": "Residual-cap multiplier",
        "wavelet_support_scale": "Wavelet-support multiplier",
    }
    tex = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Compact one-factor-at-a-time sensitivity on Houston 2018 under the 1-m representative-cell protocol.}",
        r"\label{tab:sensitivity}", r"\begin{tabular}{llccc}", r"\hline",
        r"Factor & Value & OA & AA & $\kappa$ \\", r"\hline",
    ]
    for row in rows:
        value = _fmt_num(float(row["value"])) + ("$^{*}$" if row["is_reference"] else "")
        tex.append(
            f"{factor_labels[str(row['factor'])]} & {value} & "
            f"{row['OA_mean']:.4f} $\\pm$ {row['OA_std']:.4f} & "
            f"{row['AA_mean']:.4f} $\\pm$ {row['AA_std']:.4f} & "
            f"{row['Kappa_mean']:.4f} $\\pm$ {row['Kappa_std']:.4f} \\\\"
        )
    tex += [
        r"\hline", r"\multicolumn{5}{l}{$^{*}$Shared default reference; not retrained separately for each factor.}",
        r"\end{tabular}", r"\end{table}",
    ]
    (sens_root / "sensitivity_summary.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[OK] Sensitivity table -> {sens_root}")
    return rows


# -----------------------------------------------------------------------------
# 4. Paper-ready digest and provenance
# -----------------------------------------------------------------------------

def _best_row(rows: Sequence[dict], factor: str) -> Optional[dict]:
    subset = [r for r in rows if r.get("factor") == factor]
    if not subset:
        return None
    return max(subset, key=lambda r: float(r["OA_mean"]))


def write_jstars_digest(
    core: Path,
    protocol_roots: ProtocolRoots,
    gate_rows: Sequence[dict],
    sensitivity_rows: Sequence[dict],
    out_root: Path,
) -> None:
    _banner("STEP 4/4  Export JSTARS-ready result digest")
    protocol_rows = collect_protocol_comparison(protocol_roots, out_root / "houston2018_protocols")
    digest: List[str] = [
        "# JSTARS minimal completion: paper-ready digest",
        "",
        "> Use only values generated by the recorded result folders. Do not replace missing values manually.",
        "",
        "## A. Experimental-protocol wording",
        "",
        (
            "For Houston 2018, we report both the supplied split and an additional 1-m "
            "representative-cell protocol. In the latter, repeated 0.5-m training coordinates "
            "belonging to the same original 1-m cell are collapsed to a single representative, "
            "and the remaining labeled 1-m representatives are reserved for final evaluation. "
            "All fitted preprocessing uses training samples only. We use three independent runs "
            "and report the mean and sample standard deviation of OA, AA, and kappa."
        ),
        "",
        "Important: `canonical_1m` is the code identifier. In the manuscript, do not call this "
        "an *official canonical split* unless an external dataset source explicitly establishes that claim.",
        "",
        "## B. Learned gate wording",
        "",
        (
            "The learned dataset-level gates provide a direct diagnostic of the contribution of "
            "each gated residual branch. We report both the gate activity and its effective residual "
            "strength because a small gate does not imply computational pruning: the branch is still "
            "evaluated and is functionally attenuated rather than removed at inference time."
        ),
        "",
    ]

    gate_md = out_root / "gate_table" / "gate_values_table.md"
    if gate_md.is_file():
        digest += [gate_md.read_text(encoding="utf-8").strip(), ""]

    digest += ["## C. Houston 2018 protocol result", ""]
    protocol_md = out_root / "houston2018_protocols" / "canonical1m_comparison.md"
    if protocol_md.is_file():
        digest += [protocol_md.read_text(encoding="utf-8").strip(), ""]
    else:
        digest += ["Results pending.", ""]

    digest += ["## D. Compact sensitivity", ""]
    sens_md = out_root / "sensitivity_h18_canonical1m" / "sensitivity_summary.md"
    if sens_md.is_file():
        digest += [sens_md.read_text(encoding="utf-8").strip(), ""]
    else:
        digest += ["Results pending.", ""]

    if sensitivity_rows:
        digest += [
            "Recommended conservative interpretation: the sensitivity study should be used to "
            "demonstrate robustness around the fixed configuration, not to tune on the final test set. "
            "Do not change the main-model hyperparameters after seeing this table.",
            "",
        ]
        for factor in ("gate_penalty_w", "residual_cap_scale", "wavelet_support_scale"):
            best = _best_row(sensitivity_rows, factor)
            if best is not None:
                digest.append(
                    f"- Highest observed OA within `{factor}`: value={_fmt_num(float(best['value']))}, "
                    f"OA={_fmt_metric(float(best['OA_mean']), float(best['OA_std']))}. "
                    "This is descriptive, not a post-hoc selection rule."
                )
        digest.append("")

    digest += [
        "## E. JSTARS claim calibration",
        "",
        (
            "Suggested claim: **GlobalGate CDR-GWNet achieves competitive and consistent "
            "classification performance across three HSI-LiDAR benchmarks, while the learned "
            "dataset-level gates expose the effective contribution of its residual components.**"
        ),
        "",
        "Avoid unsupported wording such as `state of the art`, `universally superior`, or "
        "`computational pruning` unless separate evidence is added.",
        "",
        "## F. Provenance",
        "",
        f"- Orchestrator timestamp: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Python executable: `{sys.executable}`",
        f"- Houston2018 core: `{core}`",
        f"- Houston2018 core SHA-256: `{_sha256(core)}`",
        f"- Existing provided result reused: `{protocol_roots.provided_reused}`",
        f"- Gate rows exported: `{len(gate_rows)}`",
        f"- Sensitivity rows exported: `{len(sensitivity_rows)}`",
    ]
    (out_root / "JSTARS_results_digest.md").write_text("\n".join(digest) + "\n", encoding="utf-8")

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "h18_core": str(core),
        "h18_core_sha256": _sha256(core),
        "h18_data_root": str(HOUSTON2018_DATA_ROOT),
        "execute_training": EXECUTE_TRAINING,
        "reuse_valid_existing_h18_provided": REUSE_VALID_EXISTING_H18_PROVIDED,
        "provided_result_reused": protocol_roots.provided_reused,
        "provided_result_root": str(protocol_roots.provided),
        "canonical_result_root": str(protocol_roots.canonical),
        "h18_common_overrides": list(H18_COMMON_OVERRIDES),
        "gate_penalty_levels": list(GATE_PENALTY_LEVELS),
        "residual_cap_scales": list(RESIDUAL_CAP_SCALES),
        "wavelet_support_scales": list(WAVELET_SUPPORT_SCALES),
        "reporting_repetitions": 3,
        "sensitivity_design": "OFAT; one shared default reference; Houston2018 canonical_1m only",
    }
    (out_root / "JSTARS_run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] Digest -> {out_root / 'JSTARS_results_digest.md'}")


def _print_final_files(root: Path) -> None:
    print("\nPaper-facing outputs:")
    for rel in [
        Path("gate_table/gate_values_table.md"),
        Path("gate_table/gate_values_table.tex"),
        Path("houston2018_protocols/canonical1m_comparison.md"),
        Path("houston2018_protocols/canonical1m_comparison.tex"),
        Path("sensitivity_h18_canonical1m/sensitivity_summary.md"),
        Path("sensitivity_h18_canonical1m/sensitivity_summary.tex"),
        Path("JSTARS_results_digest.md"),
        Path("JSTARS_run_manifest.json"),
    ]:
        path = root / rel
        state = "OK" if path.is_file() else "PENDING"
        print(f"  [{state}] {path}")


def main() -> None:
    _banner("GlobalGate CDR-GWNet -> JSTARS minimal completion runner")
    print(f"Python: {sys.executable}")
    print(f"Output: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Gate aggregation does not need raw .mat data, so do it first.
    gate_rows = build_gate_table(OUTPUT_ROOT / "gate_table")

    core = _locate_h18_core()
    print(f"[OK] H18 core: {core}")
    print(f"[OK] H18 core SHA-256: {_sha256(core)}")
    if EXECUTE_TRAINING:
        _validate_h18_data_root(HOUSTON2018_DATA_ROOT)
        print(f"[OK] H18 raw data: {HOUSTON2018_DATA_ROOT}")

    protocol_roots = run_protocol_comparison(core, OUTPUT_ROOT / "houston2018_protocols")
    sensitivity_rows = run_compact_sensitivity(
        core,
        protocol_roots.canonical,
        OUTPUT_ROOT / "sensitivity_h18_canonical1m",
    )
    write_jstars_digest(core, protocol_roots, gate_rows, sensitivity_rows, OUTPUT_ROOT)
    _print_final_files(OUTPUT_ROOT)

    if EXECUTE_TRAINING:
        print("\nDONE. Upload JSTARS_results_digest.md (or the three CSV files) for final Word polishing.")
    else:
        print("\nPLAN ONLY. Set EXECUTE_TRAINING=True when the paths above are correct.")


if __name__ == "__main__":
    main()
