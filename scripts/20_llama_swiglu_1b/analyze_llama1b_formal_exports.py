"""Audit and summarize the four-method LLaMA/SwiGLU-1B formal batch.

This analyzer is intentionally tied to the frozen 6200-step, seed-2026
analysis contract.  It preserves the seven raw W&B exports, verifies their
grain and schedules, and reports the within-run Muon/Newton crossover without
turning a single seed into a population-level claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = ("down_none", "down_diag", "newton_full", "muon")
NEWTON_METHODS = ("down_none", "down_diag", "newton_full")
TOTAL_STEPS = 6200
TOKENS_PER_STEP = 512 * 1024
TOTAL_TOKENS = TOTAL_STEPS * TOKENS_PER_STEP
PRACTICAL_MARGIN = 0.002
EXPECTED_METRICS = {
    "val/loss": list(range(0, TOTAL_STEPS + 1, 100)),
    "train/loss_step": list(range(20, TOTAL_STEPS + 1, 20)),
    "tokens/seen": list(range(0, TOTAL_STEPS + 1, 20)),
    "time/train_s": list(range(0, TOTAL_STEPS + 1, 20)),
    "performance/step_avg_ms": list(range(0, TOTAL_STEPS + 1, 20)),
    "lr/backup": list(range(0, TOTAL_STEPS + 1, 20)),
    "lr/matrix": list(range(0, TOTAL_STEPS + 1, 20)),
}
EXPECTED_FINITE_STEPS = {
    metric: (steps[2:] if metric == "performance/step_avg_ms" else steps)
    for metric, steps in EXPECTED_METRICS.items()
}
EXPECTED_K_STATE_MIB = {
    "down_none": 1728.0,
    "down_diag": 1728.755859375,
    "newton_full": 5888.25,
    "muon": 0.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, nargs=7, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def method_from_run(run_name: str) -> str:
    prefix = "llama_swiglu_"
    suffix = "_seed2026"
    if run_name.startswith(prefix) and run_name.endswith(suffix):
        method = run_name[len(prefix) : -len(suffix)]
        if method in METHODS:
            return method
    raise ValueError(f"unrecognized run name: {run_name}")


def add_check(
    rows: list[dict[str, object]],
    check: str,
    passed: bool,
    evidence: str,
    severity: str = "critical",
) -> None:
    rows.append(
        {
            "check": check,
            "status": "PASS" if passed else "FAIL",
            "severity_if_failed": severity,
            "evidence": evidence,
        }
    )


def crossing(curve: pd.DataFrame, target: float) -> dict[str, object]:
    curve = curve.sort_values("step").reset_index(drop=True)
    reached = curve[curve.val_loss <= target]
    if reached.empty:
        return {
            "reached": False,
            "first_discrete_step": math.nan,
            "interpolated_step": math.nan,
            "interpolated_tokens": math.nan,
        }
    index = int(reached.index[0])
    current = reached.iloc[0]
    if index == 0 or math.isclose(float(current.val_loss), target):
        interpolated = float(current.step)
    else:
        previous = curve.iloc[index - 1]
        high, low = float(previous.val_loss), float(current.val_loss)
        fraction = (high - target) / (high - low) if high != low else 1.0
        interpolated = float(previous.step + fraction * (current.step - previous.step))
    return {
        "reached": True,
        "first_discrete_step": int(current.step),
        "interpolated_step": interpolated,
        "interpolated_tokens": interpolated * TOKENS_PER_STEP,
    }


def sustained_positive_crossing(steps: np.ndarray, deltas: np.ndarray) -> dict[str, object]:
    """First point after which method - Muon remains strictly positive."""

    candidates = [
        index
        for index in range(len(deltas))
        if deltas[index] > 0 and bool(np.all(deltas[index:] > 0))
    ]
    if not candidates:
        return {
            "first_sustained_discrete_step": math.nan,
            "interpolated_crossover_step": math.nan,
        }
    index = candidates[0]
    discrete = int(steps[index])
    if index == 0 or deltas[index - 1] >= 0:
        interpolated = float(discrete)
    else:
        left_step, right_step = float(steps[index - 1]), float(steps[index])
        left_delta, right_delta = float(deltas[index - 1]), float(deltas[index])
        interpolated = left_step + (-left_delta) * (right_step - left_step) / (
            right_delta - left_delta
        )
    return {
        "first_sustained_discrete_step": discrete,
        "interpolated_crossover_step": interpolated,
    }


def make_plots(output: Path, val_wide: pd.DataFrame) -> None:
    colors = {
        "muon": "#111111",
        "down_none": "#2b6cb0",
        "down_diag": "#2f855a",
        "newton_full": "#c05621",
    }
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for method in METHODS:
        ax.plot(val_wide.step, val_wide[method], label=method, color=colors[method], lw=2)
    ax.axvline(4400, color="#777777", ls="--", lw=1, label="warmdown starts")
    ax.set(xlabel="Optimizer step", ylabel="Validation loss")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "validation_loss_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    for method in NEWTON_METHODS:
        ax.plot(
            val_wide.step,
            val_wide[method] - val_wide.muon,
            label=f"{method} - muon",
            color=colors[method],
            lw=2,
        )
    ax.axhline(0, color="#111111", lw=1)
    ax.axhline(PRACTICAL_MARGIN, color="#777777", ls=":", lw=1)
    ax.axvline(4400, color="#777777", ls="--", lw=1)
    ax.set(xlabel="Optimizer step", ylabel="Validation-loss delta")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "newton_minus_muon_curves.png", dpi=180)
    plt.close(fig)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    quality: pd.DataFrame,
) -> None:
    lines = ["# Measured results", ""]
    for label, table in (("summary", summary), ("comparisons", comparisons), ("quality", quality),):
        lines.extend([f"## {label}", "", "```", table.to_string(index=False), "```", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    raw_dir = output / "raw_wandb_exports"
    raw_dir.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, object]] = []
    sources: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []
    seen_metrics: set[str] = set()
    run_names: dict[str, str] = {}

    for source_arg in args.input:
        source = source_arg.resolve()
        copied = raw_dir / source.name
        if copied.exists() and sha256(copied) != sha256(source):
            raise RuntimeError(f"refusing to overwrite different evidence: {copied}")
        if not copied.exists():
            shutil.copy2(source, copied)
        frame = pd.read_csv(source)
        primary = [
            column
            for column in frame.columns
            if column != "Step"
            and not column.endswith("__MIN")
            and not column.endswith("__MAX")
        ]
        metrics = {column.rsplit(" - ", 1)[1] for column in primary}
        add_check(checks, f"{source.name}: one metric", len(metrics) == 1, repr(metrics))
        if len(metrics) != 1:
            continue
        metric = next(iter(metrics))
        seen_metrics.add(metric)
        add_check(checks, f"{metric}: recognized", metric in EXPECTED_METRICS, source.name)
        observed_steps = frame.Step.astype(int).tolist()
        add_check(
            checks,
            f"{metric}: exact step grid",
            observed_steps == EXPECTED_METRICS.get(metric),
            f"points={len(observed_steps)} range={observed_steps[0]}..{observed_steps[-1]}",
        )
        methods_seen: set[str] = set()
        for column in primary:
            run_name, parsed_metric = column.rsplit(" - ", 1)
            method = method_from_run(run_name)
            methods_seen.add(method)
            run_names.setdefault(method, run_name)
            values = pd.to_numeric(frame[column], errors="coerce")
            mins = pd.to_numeric(frame[f"{column}__MIN"], errors="coerce")
            maxs = pd.to_numeric(frame[f"{column}__MAX"], errors="coerce")
            finite = np.isfinite(values.to_numpy(dtype=float))
            finite_steps = frame.loc[finite, "Step"].astype(int).tolist()
            add_check(
                checks,
                f"{method} {metric}: expected finite grid",
                finite_steps == EXPECTED_FINITE_STEPS[metric],
                f"finite={len(finite_steps)}",
            )
            mirrors = bool(
                np.allclose(values[finite], mins[finite], rtol=0, atol=0)
                and np.allclose(values[finite], maxs[finite], rtol=0, atol=0)
            )
            add_check(
                checks,
                f"{method} {metric}: MIN/MAX mirrors",
                mirrors,
                f"finite={int(finite.sum())}",
                "high",
            )
            frames.append(
                pd.DataFrame(
                    {
                        "method": method,
                        "run_name": run_name,
                        "seed": 2026,
                        "metric": parsed_metric,
                        "step": frame.Step.astype(int),
                        "value": values,
                        "source_file": source.name,
                    }
                )
            )
        add_check(
            checks,
            f"{metric}: exact method identities",
            methods_seen == set(METHODS),
            repr(sorted(methods_seen)),
        )
        sources.append(
            {
                "source_file": source.name,
                "source_path": str(source),
                "preserved_path": str(copied),
                "sha256": sha256(source),
                "bytes": source.stat().st_size,
                "metric": metric,
                "rows": len(frame),
                "run_columns": len(primary),
            }
        )

    add_check(
        checks,
        "exact seven expected metrics",
        seen_metrics == set(EXPECTED_METRICS),
        f"observed={sorted(seen_metrics)}",
    )
    long = pd.concat(frames, ignore_index=True).sort_values(["method", "metric", "step"])
    duplicates = int(long.duplicated(["method", "metric", "step"]).sum())
    add_check(checks, "unique method/metric/step grain", duplicates == 0, f"duplicates={duplicates}")
    wide = long.pivot(index=["method", "step"], columns="metric", values="value").reset_index()
    val = wide[wide["val/loss"].notna()][["method", "step", "val/loss"]].rename(
        columns={"val/loss": "val_loss"}
    )
    val_wide = val.pivot(index="step", columns="method", values="val_loss").reset_index()

    initial = val[val.step == 0].set_index("method").val_loss
    add_check(
        checks,
        "identical step0 validation loss",
        initial.nunique(dropna=False) == 1,
        json.dumps(initial.to_dict(), sort_keys=True),
    )

    token_ok = True
    for method in METHODS:
        current = wide[wide.method == method].sort_values("step")
        token_ok = token_ok and np.array_equal(
            current["tokens/seen"].to_numpy(dtype=float),
            current.step.to_numpy(dtype=float) * TOKENS_PER_STEP,
        )
    add_check(checks, "tokens equal step * 512 * 1024", token_ok, f"final={TOTAL_TOKENS}")

    for metric in ("lr/backup", "lr/matrix"):
        curves = [
            wide[wide.method == method].sort_values("step")[metric].to_numpy(dtype=float)
            for method in METHODS
        ]
        add_check(
            checks,
            f"{metric}: identical across methods",
            all(np.array_equal(curves[0], curve) for curve in curves[1:]),
            f"points={len(curves[0])}",
        )

    summary_rows: list[dict[str, object]] = []
    for method in METHODS:
        curve = val[val.method == method].sort_values("step")
        current = wide[wide.method == method].sort_values("step")
        post = curve[curve.step >= 100]
        at = curve.set_index("step").val_loss
        last = current.iloc[-1]
        summary_rows.append(
            {
                "method": method,
                "run_name": run_names[method],
                "seed": 2026,
                "initial_val_loss": float(curve.val_loss.iloc[0]),
                "val_loss_step1000": float(at.loc[1000]),
                "val_loss_step2000": float(at.loc[2000]),
                "val_loss_step4400": float(at.loc[4400]),
                "final_val_loss": float(curve.val_loss.iloc[-1]),
                "best_val_loss": float(curve.val_loss.min()),
                "tail3_val_loss_mean": float(curve.tail(3).val_loss.mean()),
                "tail5_val_loss_mean": float(curve.tail(5).val_loss.mean()),
                "tail5_val_loss_sd": float(curve.tail(5).val_loss.std(ddof=1)),
                "normalized_val_auc_0_6200": float(
                    np.trapezoid(curve.val_loss, curve.step) / TOTAL_STEPS
                ),
                "post_initial_auc_100_6200": float(
                    np.trapezoid(post.val_loss, post.step) / (TOTAL_STEPS - 100)
                ),
                "final_train_loss_step": float(last["train/loss_step"]),
                "final_tokens": int(last["tokens/seen"]),
                "train_time_s_descriptive_only": float(last["time/train_s"]),
                "final_step_avg_ms_descriptive_only": float(last["performance/step_avg_ms"]),
                "expected_k_state_mib_from_preflight": EXPECTED_K_STATE_MIB[method],
                "quality_usable": True,
                "memory_usable_from_wandb_export": False,
                "timing_usable_for_paper": False,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["final_val_loss_rank"] = summary.final_val_loss.rank(method="min").astype(int)
    summary["auc_rank"] = summary.normalized_val_auc_0_6200.rank(method="min").astype(int)
    summary = summary.sort_values("final_val_loss_rank")
    by_method = summary.set_index("method")

    comparison_rows: list[dict[str, object]] = []
    for method in NEWTON_METHODS:
        delta = (val_wide[method] - val_wide.muon).to_numpy(dtype=float)
        steps = val_wide.step.to_numpy(dtype=int)
        post = val_wide.step > 0
        sustained = sustained_positive_crossing(steps[post], delta[post])
        comparison_rows.append(
            {
                "method": method,
                "reference": "muon",
                "final_delta_method_minus_muon": float(
                    by_method.loc[method, "final_val_loss"]
                    - by_method.loc["muon", "final_val_loss"]
                ),
                "tail5_delta_method_minus_muon": float(
                    by_method.loc[method, "tail5_val_loss_mean"]
                    - by_method.loc["muon", "tail5_val_loss_mean"]
                ),
                "auc_delta_method_minus_muon": float(
                    by_method.loc[method, "normalized_val_auc_0_6200"]
                    - by_method.loc["muon", "normalized_val_auc_0_6200"]
                ),
                "method_lower_checkpoints_excluding_step0": int((delta[post] < 0).sum()),
                "muon_lower_checkpoints_excluding_step0": int((delta[post] > 0).sum()),
                "ties_excluding_step0": int((delta[post] == 0).sum()),
                "exceeds_0p002_margin_at_final": bool(delta[-1] > PRACTICAL_MARGIN),
                "k_state_delta_mib_method_minus_muon": EXPECTED_K_STATE_MIB[method],
                **sustained,
            }
        )
    comparisons = pd.DataFrame(comparison_rows)

    target_rows: list[dict[str, object]] = []
    family_common_final = float(summary.final_val_loss.max())
    for target in (4.0, 3.8, 3.6, 3.4, 3.2, 3.0, family_common_final):
        for method in METHODS:
            target_rows.append(
                {
                    "target_val_loss": target,
                    "target_scope": (
                        "family_common_final"
                        if math.isclose(target, family_common_final)
                        else "fixed"
                    ),
                    "method": method,
                    **crossing(val[val.method == method][["step", "val_loss"]], target),
                }
            )
    targets = pd.DataFrame(target_rows)

    quality = pd.DataFrame(checks)
    quality = pd.concat(
        [
            quality,
            pd.DataFrame(
                [
                    {
                        "check": "formal local certificate supplied",
                        "status": "WARN",
                        "severity_if_failed": "critical",
                        "evidence": "need formal llama_manifest.json and per-method summaries/checkpoint metadata",
                    },
                    {
                        "check": "population-level replication",
                        "status": "WARN",
                        "severity_if_failed": "high",
                        "evidence": "seed2026 only; seed2024/2025 pending",
                    },
                    {
                        "check": "timing eligibility",
                        "status": "WARN",
                        "severity_if_failed": "high",
                        "evidence": "concurrent node usage makes W&B timing descriptive only",
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    fail_count = int((quality.status == "FAIL").sum())

    pd.DataFrame(sources).to_csv(output / "source_manifest.csv", index=False)
    long.to_csv(output / "normalized_history_long.csv", index=False)
    wide.sort_values(["method", "step"]).to_csv(output / "normalized_history_wide.csv", index=False)
    val_wide.to_csv(output / "validation_curves_wide.csv", index=False)
    summary.to_csv(output / "llama1b_formal_run_summary.csv", index=False)
    comparisons.to_csv(output / "llama1b_formal_muon_comparisons.csv", index=False)
    targets.to_csv(output / "llama1b_formal_steps_tokens_to_targets.csv", index=False)
    quality.to_csv(output / "data_quality_checks.csv", index=False)
    make_plots(output, val_wide)
    report = output / "LLAMA1B_FORMAL6200_ANALYSIS_20260724.md"
    write_report(report, summary, comparisons, quality)

    manifest = {
        "created_at": "2026-07-24",
        "status": "PASS_WITH_CAVEATS" if fail_count == 0 else "FAIL",
        "stage": "formal-6200",
        "evidence_class": "formal_quality_curve_evidence",
        "methods": list(METHODS),
        "seed": 2026,
        "steps": TOTAL_STEPS,
        "tokens": TOTAL_TOKENS,
        "approximately_10b_token_extension": False,
        "quality_usable": fail_count == 0,
        "population_claim_ready": False,
        "formal_local_certificate": "PENDING",
        "memory_usable_from_current_exports": False,
        "timing_usable": False,
        "quality_checks": {
            key: int(value) for key, value in quality.status.value_counts().to_dict().items()
        },
        "outputs": sorted(
            item.name
            for item in output.iterdir()
            if item.is_file() and item.name != "analysis_manifest.json"
        ),
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
