"""Redraw the numerical panels from the accompanying measurement tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
BLUE, RED, TEAL, GRAY = "#265f9d", "#b74c23", "#00796b", "#576375"
COLORS = [BLUE, RED, TEAL, GRAY, "#864598", "#ac7435", "#242d39", "#676c47", "#a43160", "#716e72"]
LABEL = {
    "diag": "Diagonal", "none": "Identity", "block4": "Block-4",
    "muon": "Muon", "mousse": "Mousse", "malt": "MALT", "moonlight": "Moonlight",
    "normuon": "NorMuon", "adamw": "AdamW", "malter_eq17": "MALTER-Eq17",
    "down_diag": "Down diagonal", "down_none": "Down identity",
    "newton_full": "Full", "global_diag": "Global diagonal",
}
LLAMA = ["down_diag", "down_none", "newton_full", "muon"]
ENVIRONMENTS = ["OWT", "WikiText-103", "FineWeb"]
# Two-sided Student t critical values for n = 3 or 4 matched pairs.
T95 = {3: 4.302652729911275, 4: 3.182446305284263}


def read(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def select(rows, **criteria):
    return [r for r in rows if all(r[key] == val for key, val in criteria.items())]


def levels(rows, key):
    return list(dict.fromkeys(r[key] for r in rows))


def numbers(rows, key):
    return np.array([float(r[key]) for r in rows])


def grid(rows, cols, size):
    return plt.subplots(rows, cols, figsize=size, layout="constrained", squeeze=False)


def margin(ax, horizontal=False):
    if horizontal:
        ax.axhspan(-0.002, 0.002, color="#e2e8ef", zorder=-1)
        ax.axhline(0, color=GRAY, lw=0.8)
    else:
        ax.axvspan(-0.002, 0.002, color="#e2e8ef", zorder=-1)
        ax.axvline(0, color=GRAY, lw=0.8)


def estimates(ax, groups, title, xlabel, *, paired=False):
    """Show observations and a mean with sample SD or a paired t interval."""
    if paired:
        margin(ax)
    for y, (_, vals) in enumerate(groups):
        n = len(vals)
        spread = np.std(vals, ddof=1)
        if paired:
            spread *= T95[n] / np.sqrt(n)
        ax.scatter(vals, y + np.linspace(-0.14, 0.14, n), s=15, color=TEAL, alpha=0.55)
        ax.errorbar(np.mean(vals), y, xerr=spread, fmt="D", color=BLUE, ms=5, capsize=3)
    ax.set_yticks(range(len(groups)), [key for key, _ in groups])
    ax.set(ylim=(len(groups) - 0.55, -0.45), title=title, xlabel=xlabel)
    ax.locator_params(axis="x", nbins=5)
    ax.grid(axis="x")


def gpt():
    rows = read("gpt")
    pairs = [("diag", "muon"), ("none", "muon"), ("diag", "block4"),
             ("none", "block4"), ("block4", "muon")]
    fig, axes = grid(1, 3, (13, 3.3))
    for ax, size in zip(axes[0], levels(rows, "scale")):
        subset = select(rows, scale=size)
        groups = [(f"{LABEL[a]} − {LABEL[b]}", numbers(subset, a) - numbers(subset, b))
                  for a, b in pairs]
        estimates(ax, groups, f"Modded GPT {size}", "Final loss difference", paired=True)
    return fig


def quality(complete=False):
    rows = [r for r in read("quality_state") if complete or r["method"] != "malter_eq17"]
    fields = [("optimizer_state_mib_mean", "Optimizer state", (500, 1150))]
    if not complete:
        fields.append(("peak_memory_mib_mean", "Peak memory", (37500, 39700)))
    fig, axes = grid(len(fields), 2, (11, 3.5 * len(fields)))
    for pair, (field, label, window) in zip(axes, fields):
        for zoom, ax in enumerate(pair):
            for color, row in zip(COLORS, rows):
                method = row["method"]
                loss = float(row["final_val_mean"])
                if zoom and (loss > 3.28 or float(row[field]) > window[1]):
                    continue
                ax.errorbar(float(row[field]), loss, yerr=float(row["final_val_sample_sd"]),
                            fmt="o", color=color, capsize=2, label=LABEL[method],
                            mfc="white" if method == "malter_eq17" else color)
            if zoom:
                ax.set(xlim=window, ylim=(3.258, 3.280))
            else:
                ax.legend(ncol=2, loc="upper right", fontsize=8)
            ax.set(title=label + (" (detail)" if zoom else ""), xlabel=f"{label} (MiB)",
                   ylabel="Final validation loss")
            ax.grid()
    return fig


def curves(ax, rows, methods, first, *, delta=False, raw=False, band=False):
    """Align a complete seed × step grid before taking differences."""
    key = "val_loss" if band else "loss"
    table = {(r["method"], r["seed"], int(r["step"])): float(r[key]) for r in rows}
    seeds = levels(rows, "seed")
    steps = sorted({int(r["step"]) for r in rows if int(r["step"]) >= first})
    if delta:
        margin(ax, horizontal=True)
    for color, method in zip(COLORS, methods):
        if delta and method == "muon":
            continue
        y = np.array([[table[method, s, t] - (table["muon", s, t] if delta else 0)
                       for t in steps] for s in seeds])
        if not raw:
            ax.plot(steps, y.T, color=color, alpha=0.26, lw=0.9)
        mean = y.mean(axis=0)
        if band:
            sd = y.std(axis=0, ddof=1)
            ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.15)
        ax.plot(steps, mean, color=color, label=LABEL[method], lw=1.6)
    ax.set(xlabel="Step", ylabel="Loss minus Muon" if delta else "Validation loss")
    ax.grid()


def llama():
    rows = read("llama")
    fig, axes = grid(1, 3, (13.5, 3.5))
    left, middle, right = axes[0]
    groups = [(LABEL[m], numbers(select(rows, scale="124M", method=m), "loss")) for m in LLAMA]
    estimates(left, groups, "LLaMA 124M", "Validation loss at step 6200")
    curves(middle, select(rows, scale="1B"), LLAMA, 0, delta=True)
    middle.set_title("LLaMA 1B · 3.25B tokens")
    middle.legend()
    curves(right, select(rows, scale="1B"), LLAMA, 1000, delta=True)
    right.set_title("LLaMA 1B · detail")
    return fig


def placement():
    rows = read("placement")
    fig, axes = grid(1, 2, (10, 3))
    for ax, panel, title in zip(axes[0], ["factorial", "single"],
                                ["Factorial effects", "Single module vs. all identity"]):
        part = select(rows, panel=panel)
        groups = [(m, numbers(select(part, module=m), "delta")) for m in levels(part, "module")]
        estimates(ax, groups, title, "Final loss difference", paired=True)
    return fig


def scope():
    rows = read("global_scope")
    fig, axes = grid(1, 2, (11, 3.4))
    for ax, architecture in zip(axes[0], levels(rows, "architecture")):
        part = select(rows, architecture=architecture)
        groups = []
        for env in levels(part, "environment"):
            vals = numbers(select(part, environment=env), "delta_global_minus_diagonal")
            groups.append((f"{env}  ({sum(vals < 0)}/{len(vals)})", vals))
        estimates(ax, groups, architecture, "Global minus local diagonal", paired=True)
    return fig


def regimes():
    rows = read("regimes")
    suites = levels(rows, "suite")
    methods = ["paper_block4", "diag_cproj_k", "no_cproj_k"]
    cells = [[select(rows, suite=suite, method=m)[0] for m in methods] for suite in suites]
    values = np.array([numbers(line, "mean_final_loss_delta") for line in cells])
    vmax = np.abs(values).max()
    fig, axes = grid(1, 1, (7, 4))
    ax = axes[0, 0]
    ax.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, alpha=0.55)
    for (i, j), val in np.ndenumerate(values):
        cell = cells[i][j]
        fraction = f"{cell['method_better_seed_count']}/{cell['paired_seed_count']}"
        ax.text(j, i, f"{val:+.4f}\n{fraction}", ha="center", va="center")
    ax.set_yticks(range(len(suites)), suites)
    ax.set_xticks(range(3), ["Block-4", "Diagonal", "Identity"])
    ax.set_title("NanoGPT · final loss minus Muon and lower-loss pairs")
    return fig


def depth():
    rows = read("depth")
    rules = ["early", "center", "late", "edge", "all"]
    metrics = ["endpoint", "late_window", "normalized_auc"]
    fig, axes = grid(3, 3, (11, 7.5))
    for line, metric in zip(axes, metrics):
        for ax, env in zip(line, ENVIRONMENTS):
            part = select(rows, environment=env, metric=metric)
            ax.axhline(0, color=GRAY, lw=0.8)
            for i, rule in enumerate(rules):
                v = numbers(select(part, rule=rule), "diag_minus_none")
                ax.scatter(i + np.linspace(-0.16, 0.16, len(v)), v, c=np.where(v < 0, TEAL, RED))
                ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=BLUE, fmt="D", capsize=3)
            ax.set_xticks(range(len(rules)), rules)
            ax.set_title(f"{env} · {metric.replace('_', ' ')}")
        line[0].set_ylabel("Diagonal − identity")
    return fig


def alpha():
    rows = read("alpha")
    fig, axes = grid(3, 2, (9, 7.8))
    for line, env in zip(axes, ["FineWeb", "OWT", "WikiText-103"]):
        for ax, topology in zip(line, ["block", "dense"]):
            part = select(rows, dataset=env, topology=topology)
            x = sorted(levels(part, "alpha"), key=float)
            y = np.array([[float(select(part, seed=s, alpha=a)[0]["final_val_loss"]) for a in x]
                          for s in levels(part, "seed")])
            ax.plot(x, y.T, color=GRAY, lw=1, alpha=0.4)
            ax.errorbar(x, y.mean(axis=0), yerr=y.std(axis=0, ddof=1), fmt="D-", capsize=3, color=BLUE)
            ax.set(title=f"{env} · {topology}", ylabel="Final loss", xlabel="Coupling α")
    return fig

def systems():
    rows = read("systems")
    fig, axes = grid(2, 2, (10, 6))
    measures = [("step_time_relative_pct", "Step time"), ("peak_memory_relative_pct", "Peak allocation")]
    for line, architecture in zip(axes, levels(rows, "architecture")):
        part = select(rows, architecture=architecture)
        control = LABEL[part[0]["reference"]]
        for ax, (field, title) in zip(line, measures):
            groups = [(LABEL[m], numbers(select(part, method=m), field))
                      for m in levels(part, "method")]
            ax.axvline(0, color=GRAY, lw=0.8)
            estimates(ax, groups, f"{architecture} · {title}", f"Change from {control} (%)")
    return fig


def predictors():
    rows = read("predictors")
    fig, axes = grid(1, 2, (11, 3.7))
    names = {
        "matched_g_preconditioned_relative_change_layer_median": "Preconditioned gradient",
        "runtime_ns5_update_relative_change_layer_median": "NS5 update",
        "norm_only": "Norm only", "first_order": "First order", "full_taylor": "Full Taylor",
    }
    for ax, source, title in zip(axes[0], ["MDP-05", "GEO-01B"], ["Confirmatory", "Exploratory"]):
        part = select(rows, source=source)
        labels = [f"{names[r['predictor']]} · {r['event_id'].split('_')[-1]}" for r in part]
        y = np.arange(len(labels))
        ax.axvline(0, color=GRAY, lw=0.8)
        ax.scatter(numbers(part, "pooled_correlation"), y, color=BLUE, label="Pooled")
        ax.scatter(numbers(part, "origin_centered_correlation"), y, color=RED,
                   marker="D", label="Origin centered")
        ax.scatter(numbers(part, "minimum_leave_one_origin_out"), y, color=TEAL,
                   marker="x", label="Min. leave-one-origin-out")
        ax.set_yticks(y, labels)
        ax.set(xlim=(-1, 1), ylim=(len(y) + 1, -0.6), title=f"{title} · {source}",
               xlabel="Correlation")
        ax.legend(loc="lower left", ncol=2, fontsize=8, columnspacing=1)
    return fig


def invariance():
    rows = read("invariance")
    fig, axes = grid(1, 2, (10, 3.5))
    for ax, panel, title in zip(axes[0], ["layer", "control"], ["By layer", "Pooled controls"]):
        part = select(rows, panel=panel)
        labels = []
        for i, r in enumerate(part):
            label = (f"Layer {r['layer']} · {r['checkpoint_label']}" if panel == "layer"
                     else r["category"].replace("_", " "))
            labels.append(label)
            lo, med, hi = [float(r[f"update_drift_{s}"]) for s in ("minimum", "median", "maximum")]
            ax.errorbar(med, i, xerr=[[med - lo], [hi - med]], fmt="o", color=BLUE, capsize=3)
        ax.set_yticks(range(len(part)), labels)
        ax.invert_yaxis()
        ax.set(xlim=(-0.02, 0.62), title=title, xlabel="Update drift")
    return fig


def malt():
    rows = read("malt")
    fig, axes = grid(1, 2, (10, 3.5))
    for ax, first in zip(axes[0], [0, 1000]):
        curves(ax, rows, ["malt", "malter_eq17"], first, band=True)
        ax.legend()
    return fig


def trajectories():
    rows = select(read("llama"), scale="1B")
    fig, axes = grid(2, 3, (12, 6))
    for pair, seed in zip(axes.T, levels(rows, "seed")):
        part = select(rows, seed=seed)
        curves(pair[0], part, LLAMA, 100, raw=True)
        curves(pair[1], part, LLAMA, 1000, delta=True, raw=True)
        pair[0].set_title(f"LLaMA 1B · seed {seed}")
    axes[0, 0].legend()
    return fig


def budgets():
    rows = read("budgets")
    fig, axes = grid(2, 3, (13.5, 6.5))
    for pair, step in zip(axes.T, sorted(levels(rows, "target_step"), key=int)):
        part = select(rows, target_step=step)
        loss = {(r["method"], r["seed"]): float(r["final_val_loss"]) for r in part}
        seeds = levels(part, "seed")
        title = f"{int(step) * 524_288 / 1e9:.2f}B tokens"
        for delta, ax in enumerate(pair):
            groups = []
            for method in LLAMA + ["global_diag", "moonlight"]:
                if delta and method == "muon":
                    continue
                vals = [loss[method, s] - delta * loss["muon", s] for s in seeds]
                groups.append((LABEL[method], vals))
            if delta:
                margin(ax)
            estimates(ax, groups, title, "Loss minus Muon" if delta else "Final loss")
    return fig


def refresh():
    rows = read("refresh")
    fig = plt.figure(figsize=(10, 5.3), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, :])
    for i, ticks in enumerate(([32, 64, 96, 128], [64, 96, 128], [])):
        ax.plot([0, 128], [i, i], color=COLORS[i], ls="--" if not ticks else "-")
        ax.plot(ticks, [i] * len(ticks), "|", ms=16, mew=2, color=COLORS[i])
        ax.plot([0, 31 if i == 0 else 63], [i, i], color=GRAY, lw=5)
    ax.set_yticks(range(3), ["Production", "Delayed", "Frozen"])
    ax.set(ylim=(2.5, -0.5), xticks=[0, 32, 64, 96, 128], xlabel="Replay step",
           title="Scheduled refreshes (ticks) and shared prefixes (gray)")
    for i, study in enumerate(levels(rows, "study")):
        part = select(rows, study=study)
        groups = [(f"Step {event.split('_')[-1]}", numbers(select(part, event_id=event),
                                                          "normalized_harm"))
                  for event in levels(part, "event_id")]
        ax = fig.add_subplot(gs[1, i])
        ax.axvline(0, color=GRAY, lw=0.8)
        estimates(ax, groups, study, part[0]["estimator"].capitalize())
    return fig


def crossing():
    rows = read("crossing")
    fig, axes = grid(1, 3, (12, 4.5))
    methods = levels(rows, "method")
    for ax, target in zip(axes[0], levels(rows, "target_loss")):
        labels = []
        for i, method in enumerate(methods):
            part = select(rows, method=method, target_loss=target, reached="True")
            v = numbers(part, "crossing_step")
            labels.append(f"{LABEL[method]}  {len(v)}/3")
            if len(v):
                sd = v.std(ddof=1) if len(v) > 1 else None
                ax.errorbar(v.mean(), i, xerr=sd, fmt="o", color=BLUE, capsize=3,
                            mfc=BLUE if len(v) == 3 else "white")
        ax.set_yticks(range(len(methods)), labels)
        ax.set(ylim=(len(methods) - 0.5, -0.5), title=f"Target loss {target}", xlabel="First crossing step")
        ax.grid(axis="x")
    return fig


FIGURES = {
    "2": gpt, "3": quality, "4": llama, "5": placement, "6": scope,
    "A1": regimes, "A2": lambda: quality(complete=True), "A3": depth, "A4": alpha,
    "A5": systems, "A6": predictors, "A7": invariance, "A8": malt,
    "A9": trajectories, "A10": budgets, "A11": refresh, "S1": crossing,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--only", choices=FIGURES, nargs="+", help="Figure IDs, e.g. 2 6 A10")
    parser.add_argument("--format", choices=["png", "pdf"], default="png")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "grid.color": "#e7ebef", "font.size": 9, "axes.titlesize": 11, "legend.frameon": False,
        "axes.formatter.useoffset": False, "pdf.fonttype": 42,
    })
    for number in args.only or FIGURES:
        fig = FIGURES[number]()
        path = args.out / f"figure_{number}.{args.format}"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
