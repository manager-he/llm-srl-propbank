"""Static result figures for the README.

Usage:  python visualize.py results/srl-100.jsonl        (or make_all(results_df) from a notebook)
Input:  one row per (experiment, example), as exported by visual.ipynb: evaluate_all() columns plus
        "experiment", "output" and "reference".
Output: PNGs and summary.csv in results/.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluators import ROLE, _gold, corpus_summary, f1, match, parse_output, same_span, strict

# Each prompt keeps one color in every figure (validated categorical slots 1-4, adjacent order)
PROMPTS = {
    "srl-zero-shot": ("Zero-shot", "#257de0"),
    "srl-zero-shot-no-format": ("Zero-shot, no format", "#f47230"),
    "srl-random-few-shot": ("Random few-shot", "#00b894"),
    "srl-frame-aware-few-shot": ("Frame-aware few-shot", "#f2a600"),
}
# Error types in stack order (validated as an adjacent set; the mixed category is neutral gray)
ERRORS = {
    "wrong_role": ("Wrong role", "#ee7fac"),
    "wrong_boundary": ("Wrong boundary", "#6a4ce2"),
    "wrong_role_boundary": ("Wrong role + boundary", "#9e9e9e"),
    "missing": ("Missing", "#ec4647"),
    "spurious": ("Spurious", "#008a17"),
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white", "legend.frameon": False,
})


def _prompts(df):
    return [p for p in PROMPTS if p in set(df["experiment"])]


def _grouped_bars(ax, groups, values, prompts):
    """values[prompt][group] -> bars grouped by `groups`, one bar per prompt, value labels on top."""
    width = 0.8 / len(prompts)
    for i, p in enumerate(prompts):
        xs = [g + (i - (len(prompts) - 1) / 2) * width for g in range(len(groups))]
        label, color = PROMPTS[p]
        bars = ax.bar(xs, [values[p][g] for g in groups], width, color=color, label=label, edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7.5, color=TEXT_2)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1.05)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(prompts), loc="upper left", bbox_to_anchor=(0, -0.17), fontsize=8.5)  # clears 2-line ticks


def plot_overall_f1(df, out):
    prompts = _prompts(df)
    metrics = {"Strict": "strict_f1", "Relaxed\n(head word)": "relaxed_f1", "Unlabeled\n(span only)": "unlabeled_f1", "Token": "token_f1"}
    summary = {p: corpus_summary(df[df.experiment == p].to_dict("records")) for p in prompts}
    values = {p: {m: summary[p][k] for m, k in metrics.items()} for p in prompts}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _grouped_bars(ax, list(metrics), values, prompts)
    ax.set_title(f"Micro F1 by prompt (n = {df.groupby('experiment').size().max()} propositions)")
    ax.set_ylabel("F1")
    fig.savefig(out)
    plt.close(fig)


def plot_error_breakdown(df, out):
    prompts = _prompts(df)[::-1]  # first prompt on top
    fig, ax = plt.subplots(figsize=(8, 3.4))
    left = [0] * len(prompts)
    for key, (label, color) in ERRORS.items():
        counts = [df[df.experiment == p][f"error_types.{key}"].sum() for p in prompts]
        bars = ax.barh(range(len(prompts)), counts, left=left, color=color, label=label, edgecolor="white", linewidth=2)
        ax.bar_label(bars, labels=[str(c) if c >= 10 else "" for c in counts], label_type="center", fontsize=8, color="white")
        left = [l + c for l, c in zip(left, counts)]
    for y, (p, total) in enumerate(zip(prompts, left)):
        correct = df[df.experiment == p]["error_types.correct"].sum()
        ax.text(total + 3, y, f"{correct} correct", va="center", fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(prompts)), [PROMPTS[p][0] for p in prompts])
    ax.set_xlim(0, max(left) * 1.18)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Arguments (summed over all propositions)")
    ax.set_title("Where the errors come from")
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.22), fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def group_f1(df, pattern):
    """Strict micro F1 counting only gold and predicted arguments whose role matches `pattern`."""
    tp = fp = fn = 0
    for out, ref in zip(df["output"], df["reference"]):
        keep = lambda args: [a for a in args if re.fullmatch(pattern, a["role"])]
        pred, gold = keep(parse_output(out)[0]), keep(_gold(ref))
        t = len(match(pred, gold, strict))
        tp, fp, fn = tp + t, fp + len(pred) - t, fn + len(gold) - t
    return f1(tp, fp, fn)["score"]


def plot_role_groups(df, out):
    prompts = _prompts(df)
    any_run = df[df.experiment == prompts[0]]
    count = lambda pattern: sum(bool(re.fullmatch(pattern, a["role"])) for ref in any_run["reference"] for a in _gold(ref))
    core, modifier = r"ARG\d", r"ARGM-.*"  # Python 3.11: no backslashes inside f-string expressions
    groups = {f"Core roles ARG0-5\n({count(core)} gold args)": core,
              f"Modifiers ARGM-*\n({count(modifier)} gold args)": modifier}
    values = {p: {g: group_f1(df[df.experiment == p], pat) for g, pat in groups.items()} for p in prompts}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    _grouped_bars(ax, list(groups), values, prompts)
    ax.set_title("Strict F1: core roles vs modifiers")
    ax.set_ylabel("Strict F1")
    fig.savefig(out)
    plt.close(fig)


def plot_role_confusions(df, out, top=8):
    pairs = Counter()
    for out_, ref in zip(*df[df.experiment != "srl-zero-shot-no-format"][["output", "reference"]].T.values):
        pred, gold = parse_output(out_)[0], _gold(ref)
        pairs.update(f"{gold[g]['role']}  →  {pred[p]['role']}" for p, g in match(pred, gold, same_span)
                     if pred[p]["role"] != gold[g]["role"])
    labels, counts = zip(*pairs.most_common(top)[::-1])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.barh(labels, counts, color="#666666", edgecolor="white", linewidth=2)
    ax.bar_label(bars, padding=3, fontsize=8, color=TEXT_2)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Arguments with the exact gold span but the wrong role (PropBank-labelled prompts)")
    ax.set_title("Most frequent role confusions (gold → predicted)")
    fig.savefig(out)
    plt.close(fig)


def plot_no_format_labels(df, out, top=12):
    runs = df[df.experiment == "srl-zero-shot-no-format"]
    if runs.empty:
        return
    labels = Counter(a["role"] for o in runs["output"] for a in parse_output(o)[0])
    total = sum(labels.values())
    names, counts = zip(*labels.most_common(top)[::-1])
    valid = [bool(ROLE.fullmatch(n)) for n in names]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(names, counts, color=["#9e9e9e" if v else PROMPTS["srl-zero-shot-no-format"][1] for v in valid],
            edgecolor="white", linewidth=2)
    for y, c in enumerate(counts):
        ax.text(c + 0.5, y, str(c), va="center", fontsize=8, color=TEXT_2)
    invalid_share = sum(c for n, c in labels.items() if not ROLE.fullmatch(n)) / total
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Predicted arguments ({total} total; {invalid_share:.0%} not valid PropBank labels)")
    ax.set_title("Labels the model invents when PropBank is not mentioned")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PROMPTS["srl-zero-shot-no-format"][1]),
                       plt.Rectangle((0, 0), 1, 1, color="#9e9e9e")],
              labels=["Not a PropBank label", "Valid PropBank label"], loc="lower right", fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def plot_prompt_iterations(runs, out):
    """runs: DataFrame with one row per experiment run: experiment (prompt key), version (label), strict_f1.
    One panel per prompt; each dot is one run, the bar is the mean of runs with the same prompt version."""
    prompts = [p for p in PROMPTS if p in set(runs["experiment"])]
    fig, axes = plt.subplots(1, len(prompts), figsize=(4.2 * len(prompts), 3.8), sharey=True, squeeze=False)
    for ax, p in zip(axes[0], prompts):
        label, color = PROMPTS[p]
        sub = runs[runs.experiment == p]
        versions = list(dict.fromkeys(sub["version"]))
        for x, v in enumerate(versions):
            scores = sub[sub.version == v]["strict_f1"]
            ax.scatter([x] * len(scores), scores, s=46, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            ax.hlines(scores.mean(), x - 0.22, x + 0.22, color=TEXT, linewidth=2, zorder=2)
            ax.text(x + 0.26, scores.mean(), f"{scores.mean():.3f}" + (f"\n({len(scores)} runs)" if len(scores) > 1 else ""),
                    va="center", fontsize=8, color=TEXT_2)
        ax.set_xticks(range(len(versions)), versions, fontsize=8.5)
        ax.set_xlim(-0.5, len(versions) - 0.2)
        ax.set_title(label, fontsize=11)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("Strict F1 (one dot per run)")
    fig.suptitle("Prompt iterations: run-to-run spread vs real improvement", x=0.01, ha="left", fontweight="bold")
    fig.savefig(out)
    plt.close(fig)


def summary_table(df):
    rows = {PROMPTS[p][0]: corpus_summary(df[df.experiment == p].to_dict("records")) for p in _prompts(df)}
    cols = ["n", "strict_f1", "relaxed_f1", "unlabeled_f1", "token_f1", "json_valid", "invalid_role",
            "hallucinated_span", "span_len_ratio", "perfect_proposition"]
    return pd.DataFrame(rows).T[cols].round(3)


def make_all(df, outdir="results"):
    """Render every figure plus summary.csv into `outdir`; returns the written paths."""
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)
    figures = {
        "overall_f1.png": plot_overall_f1,
        "error_breakdown.png": plot_error_breakdown,
        "role_groups.png": plot_role_groups,
        "role_confusions.png": plot_role_confusions,
        "no_format_labels.png": plot_no_format_labels,
    }
    for name, plot in figures.items():
        plot(df, outdir / name)
    summary_table(df).to_csv(outdir / "summary.csv")
    return [outdir / name for name in [*figures, "summary.csv"]]


if __name__ == "__main__":
    for path in make_all(pd.read_json(sys.argv[1] if len(sys.argv) > 1 else "results/srl-100.jsonl", lines=True)):
        print(path)
