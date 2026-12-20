"""Recompute Tables 2 and 3 from the released FineWeb measurements."""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
SEEDS = (2024, 2025, 2026)
FRESH = (2024, 2025, 2027)
# Two-sided 95% Student t critical values, indexed by degrees of freedom.
T975 = {2: 4.302652729911275, 3: 3.182446305284263}
BUDGETS = {
    "3.251B": "tokens_3p2506b",
    "6.969B": "tokens_6p9694b",
    "10.000B": "tokens_approximately_10b",
}
GPT = ("muon", "block4", "diag", "none")
LARGE_GPT = ("muon", "original_newton_muon", "selective_diag", "selective_none")
LLAMA = ("muon", "newton_full", "down_diag", "down_none")


def read_csv(base, pattern):
    paths = list(base.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one file for {pattern}, found {len(paths)}")
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select(rows, **filters):
    matches = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    if not matches:
        raise ValueError(f"Missing measurements for {filters}")
    return matches


def losses(rows, method, seeds=SEEDS, **filters):
    """Require one final validation loss per seed, independent of CSV order."""
    records = select(rows, method=method, **filters)
    actual = sorted(int(row["seed"]) for row in records)
    if actual != list(seeds):
        raise ValueError(f"{method} {filters} expected seeds {seeds}, got {actual}")
    return {int(r["seed"]): float(r["final_val_loss"]) for r in records}


def differences(first, reference):
    if first.keys() != reference.keys():
        raise ValueError("Cannot pair observations with different seed sets")
    return [first[seed] - reference[seed] for seed in sorted(first)]


def wins(first, reference):
    return sum(d < 0 for d in differences(first, reference))


def contrast(first, reference):
    delta = differences(first, reference)
    n = len(delta)
    center = mean(delta)
    margin = T975[n - 1] * stdev(delta) / math.sqrt(n)
    return (f"{center:+.6f} [{center - margin:+.6f}, {center + margin:+.6f}] "
            f"{wins(first, reference)}/{n}")


def local_routes(rows, methods, seeds=SEEDS):
    return {label: losses(rows, method, seeds) for label, method in
            zip(("Muon", "Control", "Diagonal", "Identity"), methods, strict=True)}


def quality(base):
    fresh = read_csv(base, "ex55*/**/repaired_fresh_panel_2024_2025_2027.csv")
    scope = read_csv(base, "ex50_global*/**/all_method_runs.csv")
    gpt275 = read_csv(base, "ex43*/**/record28_cells.csv")
    gpt455 = read_csv(base, "ex44*/**/record17_cells.csv")
    llama124 = read_csv(base, "ex17*/**/llama_multiseed_run_summary.csv")
    gpt_global = read_csv(base, "ex51*/**/formal_endpoints.csv")
    llama_global = read_csv(base, "ex52*/**/formal_endpoints.csv")
    independent = read_csv(base, "ex54_llama*/**/endpoint_results.csv")
    long = read_csv(base, "ex56*/**/unified_endpoint_results.csv")
    moonlight = read_csv(base, "ex57*/**/endpoint_results.csv")

    seeds275 = (*SEEDS, 2027)
    local = {
        "GPT 124M": local_routes(fresh, GPT, FRESH),
        "GPT 275M": local_routes(gpt275, LARGE_GPT, seeds275),
        "GPT 455M": local_routes(gpt455, LARGE_GPT),
        "LLaMA 124M": local_routes(llama124, LLAMA),
    }
    global_diag = {
        "GPT 124M": losses(scope, "global_diag"),
        "GPT 275M": losses(gpt_global, "global_diag", seeds275, scale="275m"),
        "GPT 455M": losses(gpt_global, "global_diag", scale="455m"),
        "LLaMA 124M": losses(llama_global, "global_diag", scale="124m"),
    }
    moon = {"LLaMA 124M": losses(independent, "moonlight", scale="124m",
                                 budget_id=BUDGETS["3.251B"])}
    large = {}
    for budget, key in BUDGETS.items():
        name = f"LLaMA 1B/{budget}"
        group = select(long, budget_id=key)
        large[name] = local_routes(group, LLAMA)
        global_diag[name] = losses(group, "global_diag")
        moon[name] = losses(moonlight, "moonlight", scale="1b", budget_id=key)

    local["LLaMA 1B/3.251B"] = large["LLaMA 1B/3.251B"]
    for panel, groups in (("2A", local), ("2C", large)):
        for name, routes in groups.items():
            for method, values in routes.items():
                sample = values.values()
                yield panel, name, method, f"{mean(sample):.6f} +/- {stdev(sample):.6f}"

    # The GPT-124M scope experiment has its own matched local comparator.
    groups = local | large
    for name, first in global_diag.items():
        ref = losses(scope, "diag") if name == "GPT 124M" else groups[name]["Diagonal"]
        means = f"{mean(first.values()):.6f} {mean(ref.values()):.6f}"
        yield "2B", name, "Global - local", f"{means} {contrast(first, ref)}"

    for name, values in moon.items():
        ref = groups[name]["Muon"]
        yield "2D", name, "Global - Muon", contrast(global_diag[name], ref)
        yield "2D", name, "Moonlight - Muon", contrast(values, ref)

    for budget in ("3.251B", "6.969B"):
        name = f"LLaMA 1B/{budget}"
        ref = large[name]["Muon"]
        other = losses(independent, "moonlight", scale="1b", budget_id=BUDGETS[budget])
        yield "2E", name, "Moonlight (long) - Muon", contrast(moon[name], ref)
        yield "2E", name, "Moonlight (independent) - Muon", contrast(other, ref)

    local_wins = sum(wins(global_diag[name], routes[method]) for name, routes in large.items()
                     for method in ("Control", "Diagonal", "Identity"))
    yield "2", "LLaMA 1B", "Global vs three local routes", f"{local_wins}/27"
    for label, cohort in (("Global", global_diag), ("Moonlight", moon)):
        count = sum(wins(routes["Muon"], cohort[name]) for name, routes in large.items())
        yield "2", "LLaMA 1B", f"Muon vs {label}", f"{count}/9"


def balanced_repeats(rows, method, start, repeat, position):
    group = select(rows, method=method)
    for field in (repeat, position):
        if sorted(int(row[field]) for row in group) != list(range(start, start + 4)):
            raise ValueError(f"Unbalanced {field} in {method} timing records")
    return group


def systems(base):
    runs = read_csv(base, "ex39*/**/training_benchmark_runs.csv")
    summary = read_csv(base, "ex39*/**/training_benchmark_summary.csv")
    llama_runs = read_csv(base, "ex42*/**/raw_runs.csv")
    fixed = read_csv(base, "ex39*/**/fixed_batch_memory.csv")
    limits = read_csv(base, "ex20*/**/exact_boundaries.csv")

    storage = {}
    for method in ("muon", "block4", "none", "diag"):
        group = balanced_repeats(runs, method, 1, "repeat", "position")
        # 512 timed updates, 512 sequences of 1,024 tokens per update.
        rate = 512 * 512 * 1024 / median(float(r["official_train_time_s"]) for r in group)
        peak = median(float(r["peak_memory_mib"]) for r in group)
        row, = select(summary, method=method)
        storage[method] = float(row["median_k_state_mib"])
        result = f"{rate / 1000:.1f} {peak:.0f} {storage[method]:.3f}"
        yield "3A", "GPT 124M", method, result

    reduction = 1 - storage["diag"] / storage["block4"]
    yield "3", "GPT 124M", "K reduction, block-4 to diagonal", f"{reduction:.0%}"

    methods = ("muon", "newton_full", "down_none", "down_diag")
    for method in methods:
        group = balanced_repeats(llama_runs, method, 0, "repeat_index", "position_index")
        rate = median(float(r["tokens_per_s"]) for r in group)
        peak = median(float(r["timed_training_peak_allocated_mib"]) for r in group)
        yield "3B", "LLaMA 1B", method, f"{rate / 1000:.1f} {peak:.0f}"

    for method in methods:
        row, = select(fixed, source_method=method, device_batch_size="32")
        limit, = select(limits, method=method)
        last = int(limit["max_success_device_batch"])
        oom = int(limit["first_oom_device_batch"])
        if oom != last + 1:
            raise ValueError(f"Non-adjacent capacity boundary for {method}")
        peak = float(row["peak_allocated_mib"])
        optimizer = float(row["optimizer_state_mib"])
        state = float(row["k_state_mib"])
        yield "3C", "LLaMA 1B", method, f"{peak:.0f} {optimizer:.1f} {state:.3f} {last}/{oom}"


def index(rows):
    values = {}
    for panel, setting, measure, value in rows:
        key = (panel, setting, measure)
        if key in values:
            raise ValueError(f"Duplicate result for {key}")
        values[key] = value
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository root containing core-results/ (defaults to script parent)")
    args = parser.parse_args()
    base = args.root / "core-results" / "results"
    try:
        actual = index([*quality(base / "02_main_quality"), *systems(base / "05_systems")])
        with (HERE / "paper_values.tsv").open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, delimiter="\t")
            if next(rows, []) != ["panel", "setting", "measure", "value"]:
                raise ValueError("Invalid header in paper_values.tsv")
            expected = index(rows)
    except (KeyError, ValueError, OSError, csv.Error, ArithmeticError) as error:
        parser.error(str(error))

    print("panel\tsetting\tmeasure\tvalue")
    errors = 0
    for key in dict.fromkeys([*expected, *actual]):
        print(*key, actual.get(key, "MISSING"), sep="\t")
        if actual.get(key) != expected.get(key):
            print(f"{key}: expected {expected.get(key)!r}, got {actual.get(key)!r}", file=sys.stderr)
            errors += 1
    if errors:
        sys.exit(f"{errors} mismatches")
    print(f"Verified {len(actual)} results against Tables 2 and 3.", file=sys.stderr)


if __name__ == "__main__":
    main()
