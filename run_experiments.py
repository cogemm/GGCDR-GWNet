#!/usr/bin/env python3
"""TGRS experiment driver for GlobalGate CDR-GWNet.

This file intentionally keeps the three frozen dataset training programs as
subprocesses.  That makes every paper experiment auditable: each output folder
contains the original program's manifest, per-run metrics, and learned gates.

Subcommands
-----------
gate-table   Aggregate learned global gates/effective strengths over three runs.
canonical1m  Run/collect Houston2018 provided vs canonical_1m protocols.
sensitivity  Run/collect three OFAT sensitivity studies without duplicate defaults.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    paper_name: str
    script: Path
    gate_csv_rel: Path
    summary_rel: Path
    supports_m: Tuple[float, ...]
    max_args: Tuple[Tuple[str, float], ...]
    light_artifact_args: Tuple[str, ...]


SPECS: Dict[str, DatasetSpec] = {
    "h13": DatasetSpec(
        key="h13",
        paper_name="Houston2013",
        script=HERE / "core" / "houston2013_globalgate.py",
        gate_csv_rel=Path("summary/learned_global_gates.csv"),
        summary_rel=Path("summary/summary_metrics.json"),
        supports_m=(5.0, 10.0, 20.0, 30.0),
        max_args=(
            ("--cdr-residual-max", 0.25),
            ("--wavelet-residual-max", 0.20),
            ("--strip-residual-max", 0.20),
            ("--urban-mix-max", 0.20),
        ),
        light_artifact_args=("--no-save-artifacts", "--skip-all-labeled-map"),
    ),
    "h18": DatasetSpec(
        key="h18",
        paper_name="Houston2018",
        script=HERE / "core" / "houston2018_globalgate.py",
        gate_csv_rel=Path("summary/learned_global_gates.csv"),
        summary_rel=Path("summary/summary_metrics.json"),
        supports_m=(1.0, 2.0, 4.0, 6.0),
        max_args=(
            ("--cdr-residual-max", 0.25),
            ("--wavelet-residual-max", 0.20),
            ("--strip-residual-max", 0.20),
            ("--urban-mix-max", 0.20),
        ),
        light_artifact_args=("--no-save-artifacts", "--skip-all-labeled-map"),
    ),
    "muufl": DatasetSpec(
        key="muufl",
        paper_name="MUUFL",
        script=HERE / "core" / "muufl_globalgate.py",
        gate_csv_rel=Path("learned_global_gates.csv"),
        summary_rel=Path("summary/summary_metrics.json"),
        supports_m=(2.0, 4.0, 8.0, 12.0),
        max_args=(
            ("--cdr-alpha-max", 0.25),
            ("--wavelet-alpha-max", 0.20),
            ("--strip-alpha-max", 0.20),
            ("--urban-mix-max", 0.20),
        ),
        light_artifact_args=(),
    ),
}


def _fmt_number(value: float) -> str:
    if math.isclose(value, round(value), rel_tol=0.0, abs_tol=1e-12):
        return str(int(round(value)))
    return f"{value:.8g}"


def _cmd_text(cmd: Sequence[str]) -> str:
    if sys.platform.startswith("win"):
        return subprocess.list2cmdline(list(cmd))
    return shlex.join(list(cmd))


def _summary_exists(spec: DatasetSpec, output_dir: Path) -> bool:
    return (output_dir / spec.summary_rel).is_file()


def _run_logged(cmd: Sequence[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[RUN] {_cmd_text(cmd)}")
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
        raise RuntimeError(f"Experiment failed with exit code {code}; see {log_path}")


def _read_summary(path: Path) -> Mapping[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(summary: Mapping[str, object], name: str) -> Tuple[float, float]:
    # All three frozen programs use these canonical keys.
    return float(summary[f"{name}_mean"]), float(summary[f"{name}_std"])


def _latex_escape(value: object) -> str:
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&")):
        text = text.replace(old, new)
    return text


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def collect_gate_table(result_roots: Mapping[str, Path], output_dir: Path) -> None:
    long_rows: List[dict] = []
    for key, root in result_roots.items():
        spec = SPECS[key]
        candidates = [root / spec.gate_csv_rel, root / "learned_global_gates.csv"]
        gate_path = next((p for p in candidates if p.is_file()), None)
        if gate_path is None:
            raise FileNotFoundError(
                f"{spec.paper_name}: cannot find learned_global_gates.csv below {root}"
            )
        grouped: Dict[str, List[Tuple[float, float]]] = {}
        with gate_path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                component = str(row["component"]).strip()
                grouped.setdefault(component, []).append(
                    (float(row["global_gate"]), float(row["effective_strength"]))
                )
        for component, values in grouped.items():
            gates = [item[0] for item in values]
            strengths = [item[1] for item in values]
            ddof_ok = len(values) > 1
            long_rows.append(
                {
                    "dataset": spec.paper_name,
                    "component": component,
                    "n_runs": len(values),
                    "global_gate_mean": statistics.fmean(gates),
                    "global_gate_sample_std": statistics.stdev(gates) if ddof_ok else 0.0,
                    "effective_strength_mean": statistics.fmean(strengths),
                    "effective_strength_sample_std": statistics.stdev(strengths) if ddof_ok else 0.0,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "component", "n_runs", "global_gate_mean", "global_gate_sample_std",
        "effective_strength_mean", "effective_strength_sample_std",
    ]
    _write_csv(output_dir / "gate_values_long.csv", fields, long_rows)

    md = [
        "| Dataset | Component | Global gate (mean ± sample std) | Effective strength (mean ± sample std) |",
        "|---|---|---:|---:|",
    ]
    for row in long_rows:
        md.append(
            f"| {row['dataset']} | {row['component']} | "
            f"{row['global_gate_mean']:.4f} ± {row['global_gate_sample_std']:.4f} | "
            f"{row['effective_strength_mean']:.4f} ± {row['effective_strength_sample_std']:.4f} |"
        )
    (output_dir / "gate_values_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Learned dataset-level global gate activities and effective strengths (three runs).}",
        r"\label{tab:learned_gates}",
        r"\begin{tabular}{llcc}",
        r"\hline",
        r"Dataset & Component & Gate activity & Effective strength \\",
        r"\hline",
    ]
    for row in long_rows:
        tex.append(
            f"{_latex_escape(row['dataset'])} & {_latex_escape(row['component'])} & "
            f"{row['global_gate_mean']:.4f} $\\pm$ {row['global_gate_sample_std']:.4f} & "
            f"{row['effective_strength_mean']:.4f} $\\pm$ {row['effective_strength_sample_std']:.4f} \\\\"
        )
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (output_dir / "gate_values_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[SAVED] gate table -> {output_dir.resolve()}")


def collect_canonical1m(output_root: Path) -> None:
    rows: List[dict] = []
    for protocol in ("provided", "canonical_1m"):
        run_root = output_root / protocol
        summary_path = run_root / SPECS["h18"].summary_rel
        if not summary_path.is_file():
            continue
        summary = _read_summary(summary_path)
        manifest_path = run_root / "experiment_manifest.json"
        manifest = _read_summary(manifest_path) if manifest_path.is_file() else {}
        oa = _metric(summary, "OA")
        aa = _metric(summary, "AA")
        kp = _metric(summary, "Kappa")
        rows.append(
            {
                "protocol": protocol,
                "train_label_count": manifest.get("train_label_count", ""),
                "test_label_count": manifest.get("test_label_count", ""),
                "OA_mean": oa[0], "OA_std": oa[1],
                "AA_mean": aa[0], "AA_std": aa[1],
                "Kappa_mean": kp[0], "Kappa_std": kp[1],
            }
        )
    if not rows:
        print("[COLLECT] no completed Houston2018 protocol runs yet.")
        return
    fields = [
        "protocol", "train_label_count", "test_label_count", "OA_mean", "OA_std",
        "AA_mean", "AA_std", "Kappa_mean", "Kappa_std",
    ]
    _write_csv(output_root / "canonical1m_comparison.csv", fields, rows)
    tex = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Houston 2018 protocol sensitivity (mean $\pm$ sample standard deviation over three runs).}",
        r"\label{tab:h18_canonical}", r"\begin{tabular}{lrrccc}", r"\hline",
        r"Protocol & Train & Test & OA & AA & $\kappa$ \\", r"\hline",
    ]
    for row in rows:
        tex.append(
            f"{_latex_escape(row['protocol'])} & {row['train_label_count']} & {row['test_label_count']} & "
            f"{row['OA_mean']:.4f} $\\pm$ {row['OA_std']:.4f} & "
            f"{row['AA_mean']:.4f} $\\pm$ {row['AA_std']:.4f} & "
            f"{row['Kappa_mean']:.4f} $\\pm$ {row['Kappa_std']:.4f} \\\\"
        )
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (output_root / "canonical1m_comparison.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[SAVED] canonical_1m comparison -> {output_root.resolve()}")


def canonical1m_command(args: argparse.Namespace) -> None:
    spec = SPECS["h18"]
    data_root = Path(args.data_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    for protocol in ("provided", "canonical_1m"):
        out = output_root / protocol
        cmd = [
            args.python, str(spec.script), "--data-root", str(data_root), "--output-dir", str(out),
            "--protocol", protocol, "--runs", "3", *spec.light_artifact_args,
        ]
        if not args.execute:
            print(f"[PLAN] {_cmd_text(cmd)}")
            continue
        if _summary_exists(spec, out) and not args.force:
            print(f"[SKIP] completed: {out}")
            continue
        _run_logged(cmd, out / "driver.log")
    collect_canonical1m(output_root)


@dataclass(frozen=True)
class SensitivityPoint:
    factor: str
    display_value: str
    tag: str
    extra_args: Tuple[str, ...]
    is_reference: bool = False


def sensitivity_points(spec: DatasetSpec) -> List[SensitivityPoint]:
    points = [SensitivityPoint("reference", "default", "reference", (), True)]
    for value in (0.0, 1e-5, 1e-4):  # default 5e-5 is represented by reference
        points.append(
            SensitivityPoint(
                "gate_penalty_w", _fmt_number(value), f"gate_{value:.0e}",
                ("--gate-penalty-w", _fmt_number(value)),
            )
        )
    for scale in (0.50, 0.75, 1.25):  # scale=1 is reference
        extra: List[str] = []
        for name, base in spec.max_args:
            extra += [name, _fmt_number(base * scale)]
        points.append(
            SensitivityPoint("residual_cap_scale", _fmt_number(scale), f"cap_{scale:.2f}", tuple(extra))
        )
    # >1 is intentionally excluded: the largest support would exceed the patch FOV
    # in Houston2018 and MUUFL, making the physical-scale interpretation invalid.
    for scale in (0.50, 0.75):  # scale=1 is reference
        supports = ",".join(_fmt_number(v * scale) for v in spec.supports_m)
        points.append(
            SensitivityPoint(
                "wavelet_support_scale", _fmt_number(scale), f"support_{scale:.2f}",
                ("--wavelet-supports-m", supports),
            )
        )
    return points


def _point_output_dir(root: Path, dataset: str, point: SensitivityPoint) -> Path:
    if point.is_reference:
        return root / dataset / "reference"
    return root / dataset / point.factor / point.tag


def _sensitivity_cmd(
    args: argparse.Namespace,
    dataset: str,
    point: SensitivityPoint,
    data_root: Path,
    output_dir: Path,
) -> List[str]:
    spec = SPECS[dataset]
    cmd = [
        args.python, str(spec.script), "--data-root", str(data_root), "--output-dir", str(output_dir),
        "--runs", "3", *spec.light_artifact_args,
    ]
    if dataset == "h18":
        cmd += ["--protocol", args.h18_protocol]
    if dataset == "muufl":
        split_dir = Path(args.muufl_split_dir).expanduser().resolve()
        cmd += ["--split-dir", str(split_dir)]
    cmd += list(point.extra_args)
    return cmd


def collect_sensitivity(root: Path, datasets: Sequence[str]) -> None:
    rows: List[dict] = []
    defaults = {
        "gate_penalty_w": "5e-05",
        "residual_cap_scale": "1",
        "wavelet_support_scale": "1",
    }
    for dataset in datasets:
        spec = SPECS[dataset]
        reference_dir = root / dataset / "reference"
        reference_summary = reference_dir / spec.summary_rel
        reference = _read_summary(reference_summary) if reference_summary.is_file() else None
        factor_rows: Dict[str, List[Tuple[str, Path, Mapping[str, object]]]] = {
            "gate_penalty_w": [], "residual_cap_scale": [], "wavelet_support_scale": []
        }
        if reference is not None:
            for factor, value in defaults.items():
                factor_rows[factor].append((value, reference_dir, reference))
        for point in sensitivity_points(spec):
            if point.is_reference:
                continue
            out = _point_output_dir(root, dataset, point)
            summary_path = out / spec.summary_rel
            if summary_path.is_file():
                factor_rows[point.factor].append((point.display_value, out, _read_summary(summary_path)))
        for factor, items in factor_rows.items():
            items.sort(key=lambda item: float(item[0]))
            for value, out, summary in items:
                oa = _metric(summary, "OA")
                aa = _metric(summary, "AA")
                kp = _metric(summary, "Kappa")
                rows.append(
                    {
                        "dataset": spec.paper_name,
                        "factor": factor,
                        "value": value,
                        "OA_mean": oa[0], "OA_std": oa[1],
                        "AA_mean": aa[0], "AA_std": aa[1],
                        "Kappa_mean": kp[0], "Kappa_std": kp[1],
                        "result_dir": str(out.resolve()),
                    }
                )
    if not rows:
        print("[COLLECT] no completed sensitivity summaries yet.")
        return
    fields = [
        "dataset", "factor", "value", "OA_mean", "OA_std", "AA_mean", "AA_std",
        "Kappa_mean", "Kappa_std", "result_dir",
    ]
    _write_csv(root / "sensitivity_summary.csv", fields, rows)
    md = [
        "| Dataset | Factor | Value | OA | AA | Kappa |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        md.append(
            f"| {row['dataset']} | {row['factor']} | {row['value']} | "
            f"{row['OA_mean']:.4f} ± {row['OA_std']:.4f} | "
            f"{row['AA_mean']:.4f} ± {row['AA_std']:.4f} | "
            f"{row['Kappa_mean']:.4f} ± {row['Kappa_std']:.4f} |"
        )
    (root / "sensitivity_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[SAVED] sensitivity summary -> {root.resolve()}")


def sensitivity_command(args: argparse.Namespace) -> None:
    root = Path(args.output_root).expanduser().resolve()
    data_roots = {
        "h13": args.h13_data_root,
        "h18": args.h18_data_root,
        "muufl": args.muufl_data_root,
    }
    total_configs = 0
    for dataset in args.datasets:
        raw_root = data_roots[dataset]
        if args.execute and not raw_root:
            raise ValueError(f"--{dataset}-data-root is required when --execute is used")
        data_root = Path(raw_root).expanduser().resolve() if raw_root else Path(f"<{dataset.upper()}_DATA_ROOT>")
        for point in sensitivity_points(SPECS[dataset]):
            total_configs += 1
            out = _point_output_dir(root, dataset, point)
            cmd = _sensitivity_cmd(args, dataset, point, data_root, out)
            if not args.execute:
                print(f"[PLAN] {_cmd_text(cmd)}")
                continue
            if _summary_exists(SPECS[dataset], out) and not args.force:
                print(f"[SKIP] completed: {out}")
                continue
            _run_logged(cmd, out / "driver.log")
    print(
        f"[INFO] {total_configs} unique configurations; each formal command contains 3 runs "
        f"({3 * total_configs} model repetitions before MUUFL's internal train-only selection folds)."
    )
    collect_sensitivity(root, args.datasets)


def gate_table_command(args: argparse.Namespace) -> None:
    roots: Dict[str, Path] = {}
    for key in SPECS:
        raw = getattr(args, key)
        if raw:
            roots[key] = Path(raw).expanduser().resolve()
    if not roots:
        raise ValueError("Provide at least one of --h13, --h18, --muufl")
    collect_gate_table(roots, Path(args.output_dir).expanduser().resolve())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper-ready TGRS experiment driver")
    sub = parser.add_subparsers(dest="command", required=True)

    gate = sub.add_parser("gate-table", help="Aggregate learned global gate values")
    gate.add_argument("--h13", help="Houston2013 completed result root")
    gate.add_argument("--h18", help="Houston2018 completed result root")
    gate.add_argument("--muufl", help="MUUFL completed result root")
    gate.add_argument("--output-dir", default=str(HERE / "results" / "gate_table"))
    gate.set_defaults(func=gate_table_command)

    can = sub.add_parser("canonical1m", help="Houston2018 provided vs canonical_1m")
    can.add_argument("--data-root", required=True)
    can.add_argument("--output-root", default=str(HERE / "results" / "houston2018_protocols"))
    can.add_argument("--python", default=sys.executable)
    can.add_argument("--execute", action="store_true", help="Actually run training; otherwise print the plan")
    can.add_argument("--force", action="store_true", help="Rerun even when summary_metrics.json exists")
    can.set_defaults(func=canonical1m_command)

    sens = sub.add_parser("sensitivity", help="Three OFAT sensitivity studies")
    sens.add_argument("--datasets", nargs="+", choices=list(SPECS), default=list(SPECS))
    sens.add_argument("--h13-data-root")
    sens.add_argument("--h18-data-root")
    sens.add_argument("--muufl-data-root")
    sens.add_argument("--h18-protocol", choices=["provided", "canonical_1m"], default="canonical_1m")
    sens.add_argument("--muufl-split-dir", default=str(HERE / "results" / "muufl_shared_splits"))
    sens.add_argument("--output-root", default=str(HERE / "results" / "sensitivity"))
    sens.add_argument("--python", default=sys.executable)
    sens.add_argument("--execute", action="store_true", help="Actually run training; otherwise print the plan")
    sens.add_argument("--force", action="store_true")
    sens.set_defaults(func=sensitivity_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
