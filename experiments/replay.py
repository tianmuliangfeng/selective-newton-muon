"""Recompute the short-horizon refresh comparisons and predictor diagnostics."""

import argparse
import csv
from itertools import chain, permutations, product
from math import isclose
from pathlib import Path
from statistics import correlation, mean, stdev

ROOT = Path(__file__).resolve().parents[1]
EVENTS = {"production_refresh_32": (48, "production_newton_muon"),
          "delayed_refresh_64": (80, "delayed_down_refresh")}
ORIGINS = ("early_muon", "early_newton_full", "late_muon", "late_newton_full")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def equal(x, y):
    check(isclose(float(x), float(y), abs_tol=1e-12, rel_tol=1e-10), f"{x} differs from {y}")


def fixed_time(rows):
    loss = {(r["checkpoint_cell"], int(r["data_replica"]), int(r["optimizer_step"]), r["arm"]):
            float(r["heldout_loss"]) for r in rows}
    check(len(loss) == len(rows), "Duplicate replay observation")
    for event, (step, arm) in EVENTS.items():
        for origin, replica in product(ORIGINS, range(3)):
            start = loss[origin, replica, 0, "frozen_down_refresh"]
            equal(start, loss[origin, replica, 0, arm])
            treated = loss[origin, replica, step, arm]
            frozen = loss[origin, replica, step, "frozen_down_refresh"]
            yield (event, origin, replica), (treated - frozen) / start


def direct_effect(study, values, figure):
    expected = {(r["event_id"], r["origin"], int(r["replica"])): r["normalized_harm"]
                for r in figure if r["study"] == study}
    check(values.keys() == expected.keys(), f"{study} differs from Figure A11")
    for key, value in values.items():
        equal(value, expected[key])
    for event in EVENTS:
        sample = [v for k, v in values.items() if k[0] == event]
        positives = sum(v > 0 for v in sample)
        check(positives == len(sample) == 12, f"Unexpected count for {study}, {event}")
        print(f"{study} {event}  {positives}/12 positive  mean {mean(sample):.9f}  SD {stdev(sample):.9f}")


def ranks(values):
    order = {v: i for i, v in enumerate(sorted(values))}
    check(len(order) == len(values), "The released predictor data should have no ties")
    return [order[v] for v in values]


def blocks(values):
    return [values[i:i + 3] for i in range(0, 12, 3)]


def centered(values):
    return [v - mean(group) for group in blocks(values) for v in group]


def exact_p(x, y):
    # Rank margins are fixed. The rank dot product orders permutations by Spearman rho.
    a, b = ranks(x), ranks(y)
    observed = sum(i * j for i, j in zip(a, b))
    draws = product(*(permutations(group) for group in blocks(b)))
    higher = sum(sum(i * j for i, j in zip(a, chain.from_iterable(draw))) >= observed
                 for draw in draws)
    return higher / (6 ** 4)


def predictors(summary, confirm, discovery):
    tests = []
    exploratory = 0
    for row in summary:
        primary = bool(row["one_sided_exact_p"])
        source = confirm if primary else discovery
        event = row["event_id"]
        name = row["predictor"] + ("" if primary else "_predictor")
        outcome = "oriented_endpoint_loss_harm" if primary else "endpoint_normalized_loss_harm"
        unit = {(r["origin"], int(r["data_replica"])): r for r in source if r["event_id"] == event}
        replicas = range(3, 6) if primary else range(9, 12)
        check(set(unit) == set(product(ORIGINS, replicas)), f"Unexpected cohort for {name}")
        x, y = [[float(unit[k][field]) for k in sorted(unit)] for field in (name, outcome)]
        equal(correlation(ranks(x), ranks(y)), row["pooled_correlation"])
        a, b = centered(x), centered(y)
        within = correlation(a, b) if primary else correlation(ranks(a), ranks(b))
        equal(within, row["origin_centered_correlation"])
        leave_out = [correlation(ranks(x[:i] + x[i+3:]), ranks(y[:i] + y[i+3:]))
                     for i in range(0, 12, 3)]
        equal(min(leave_out), row["minimum_leave_one_origin_out"])
        check(row["candidate_gate_passed"].lower() == "false", f"Unexpected pass for {name}")
        if primary:
            p = exact_p(x, y)
            equal(p, row["one_sided_exact_p"])
            tests.append((p, row["holm_adjusted_p"]))
        else:
            exploratory += 1
    check(len(tests) == 4 and exploratory == 6, "Unexpected test counts")
    adjusted = 0
    for i, (p, recorded) in enumerate(sorted(tests)):
        adjusted = min(1, max(adjusted, (len(tests) - i) * p))
        equal(adjusted, recorded)
        check(adjusted > 0.05, "Unexpected Holm rejection")
    print("MDP-05  0/4 Holm rejections at 0.05")
    print("GEO-01B  0/6 recorded predictor passes, correlations verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-results", type=Path, default=ROOT / "core-results")
    parser.add_argument("--figure-data", type=Path, default=ROOT / "experiments/figures/data")
    args = parser.parse_args()
    results = args.core_results / "results/04_mechanism"
    closure = results / "mechanism_closure"
    support = args.core_results / "supporting"
    primary = read(results / "ex37_refresh_mediation/evaluation_all.csv")
    confirm = read(support / "mdp05_confirmatory_update_shock/unit_event_joined.csv")
    discovery = read(closure / "geo01b_unit_outcomes.csv")
    figure = read(args.figure_data / "refresh.csv")
    check(len(figure) == 48 and len(confirm) == len(discovery) == 24, "Unexpected panel size")
    direct_effect("MECH-09R", dict(fixed_time(primary)), figure)
    values = {(r["event_id"], r["origin"], int(r["data_replica"])):
              float(r["oriented_endpoint_loss_harm"]) for r in confirm}
    direct_effect("MDP-05", values, figure)
    predictors(read(closure / "predictor_gate_summary.csv"), confirm, discovery)

    audit = support / "mdp04_refresh_streaming"
    total = sum(int(r["layer_count"]) for r in read(audit / "refresh_unit_event_summary.csv"))
    failed = read(audit / "resolvent_threshold_failures.csv")
    check(total == 432 and len(failed) == 6 and
          all(float(r["runtime_resolvent_relative_residual"]) > 0.01 for r in failed),
          "Unexpected residual audit")
    print(f"MDP-04  {len(failed)}/{total} reported residual failures, diagnostics only")


if __name__ == "__main__":
    main()
