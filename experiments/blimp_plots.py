"""Figures for Experiment 2 (BLiMP), laid out like the ones in the assignment description.

Can also be run on its own to redraw figures from saved ``summary.json`` files, e.g.

    python experiments/blimp_plots.py experiments/results/blimp/epoch_1/summary.json \
        experiments/results/blimp/epoch_10/summary.json --out-dir experiments/results/blimp
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Per-term accuracies (%) printed on the "representative results" figures in the assignment PDF.
ASSIGNMENT_REFERENCE = {
    1: {
        "anaphor_agreement": 70.4, "argument_structure": 60.0, "binding": 62.6,
        "control_raising": 60.1, "determiner_noun_agreement": 65.6, "ellipsis": 36.5,
        "filler_gap_dependency": 65.6, "irregular_forms": 91.0, "island_effects": 39.0,
        "npi_licensing": 52.4, "quantifiers": 49.0, "s-selection": 60.9,
        "subject_verb_agreement": 50.6,
    },
    10: {
        "anaphor_agreement": 88.4, "argument_structure": 66.6, "binding": 67.1,
        "control_raising": 62.9, "determiner_noun_agreement": 83.6, "ellipsis": 64.8,
        "filler_gap_dependency": 67.4, "irregular_forms": 82.8, "island_effects": 47.2,
        "npi_licensing": 53.6, "quantifiers": 66.6, "s-selection": 72.4,
        "subject_verb_agreement": 62.4,
    },
}
ASSIGNMENT_REFERENCE_MEAN = {1: 58.7, 10: 68.2}

# Colours: one blue for a single run; a light-to-dark blue ramp for runs ordered by training time.
BAR_COLOR = "#257de0"
ORDINAL_BLUES = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
                 "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
TEXT = "#191919"
TEXT_SECONDARY = "#555555"
CHANCE = "#9c9c9c"
GRID = "#e6e6e6"
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 0.6}  # keeps dashed lines off the numbers

# One colour per linguistic term, as in the assignment's figures (matplotlib's tab20 palette in the
# terms' alphabetical order). Fixed per term, so a term keeps its colour in every figure.
TERM_COLORS = {
    "anaphor_agreement": "#1f77b4", "argument_structure": "#aec7e8", "binding": "#ff7f0e",
    "control_raising": "#ffbb78", "determiner_noun_agreement": "#2ca02c", "ellipsis": "#98df8a",
    "filler_gap_dependency": "#d62728", "irregular_forms": "#ff9896", "island_effects": "#9467bd",
    "npi_licensing": "#c5b0d5", "quantifiers": "#8c564b", "s-selection": "#c49c94",
    "subject_verb_agreement": "#e377c2",
}


def pretty_term(term: str) -> str:
    return term.replace("_", " ")


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _ordinal_colors(n: int) -> list[str]:
    if n == 1:
        return [BAR_COLOR]
    picks = {2: (2, 8), 3: (0, 4, 8), 4: (0, 2, 5, 8)}
    if n in picks:
        return [ORDINAL_BLUES[i] for i in picks[n]]
    step = (len(ORDINAL_BLUES) - 1) / (n - 1)
    return [ORDINAL_BLUES[round(i * step)] for i in range(n)]


def plot_by_term(summary: dict, out_path, reference_epoch: int | None = None, title: str | None = None):
    """Horizontal bar chart of accuracy per linguistics term (the assignment's figure)."""
    terms = sorted(summary["per_term"])
    values = [summary["per_term"][t]["accuracy_pct"] for t in terms]
    mean = summary["overall"]["mean_over_terms_pct"]
    reference = ASSIGNMENT_REFERENCE.get(reference_epoch) if reference_epoch else None

    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = list(range(len(terms)))
    ax.barh(y, values, height=0.72, color=[TERM_COLORS.get(t, BAR_COLOR) for t in terms], zorder=2)
    ax.axvline(50, color=CHANCE, linestyle="--", linewidth=1.1, zorder=3)
    ax.axvline(mean, color=TEXT, linestyle="--", linewidth=1.1, zorder=3)

    handles = [
        Line2D([], [], color=CHANCE, linestyle="--", linewidth=1.1, label="chance (50%)"),
        Line2D([], [], color=TEXT, linestyle="--", linewidth=1.1, label=f"mean ({mean:.1f}%)"),
    ]
    if reference:
        ref_vals = [reference.get(t) for t in terms]
        ys = [yy for yy, v in zip(y, ref_vals) if v is not None]
        xs = [v for v in ref_vals if v is not None]
        # a little taller than the bars, so the mark stays visible on dark colours
        ax.scatter(xs, ys, marker="|", s=420, linewidths=2.2, color=TEXT, zorder=4)
        ref_mean = ASSIGNMENT_REFERENCE_MEAN[reference_epoch]
        handles.append(Line2D([], [], color=TEXT, marker="|", markersize=16, markeredgewidth=2.2,
                              linestyle="none",
                              label=f"assignment, {reference_epoch} epoch{'s' if reference_epoch > 1 else ''}"
                                    f" (mean {ref_mean:.1f}%)"))

    for yy, v, t in zip(y, values, terms):
        x_text = v + 1.0
        ref_v = reference.get(t) if reference else None
        if ref_v is not None and v - 0.5 < ref_v < v + 6:  # tick right after the bar: label goes past it
            x_text = ref_v + 1.0
        ax.text(x_text, yy, f"{v:.1f}", va="center", ha="left", fontsize=9, color=TEXT_SECONDARY, zorder=5,
                bbox=LABEL_BOX)

    ax.set_yticks(y, [pretty_term(t) for t in terms])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("accuracy (%)", color=TEXT)
    _style_axes(ax)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    ax.set_title(title or f"BLiMP accuracy by linguistic term: {summary['label']}", loc="left",
                 fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_comparison(summaries: list[dict], out_path, title: str | None = None):
    """Dot plot: one row per linguistics term, one dot per run (light = earliest, dark = latest)."""
    terms = sorted(set().union(*(s["per_term"] for s in summaries)))
    n = len(summaries)
    colors = _ordinal_colors(n)
    nan = float("nan")
    table = [[s["per_term"].get(t, {}).get("accuracy_pct", nan) for s in summaries] for t in terms]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axvline(50, color=CHANCE, linestyle="--", linewidth=1.1, zorder=1)
    handles = [Line2D([], [], color=CHANCE, linestyle="--", linewidth=1.1, label="chance (50%)")]
    for row, vals in enumerate(table):
        present = [v for v in vals if v == v]
        if len(present) > 1:
            ax.plot([min(present), max(present)], [row, row], color="#cfcfcf", linewidth=2.5, zorder=2,
                    solid_capstyle="round")
        if n == 2 and len(present) == 2:  # label the two ends: left value on the left, right on the right
            lo, hi = sorted(present)
            ax.text(lo - 1.6, row, f"{lo:.1f}", va="center", ha="right", fontsize=8.5, color=TEXT_SECONDARY,
                    bbox=LABEL_BOX, zorder=6)
            ax.text(hi + 1.6, row, f"{hi:.1f}", va="center", ha="left", fontsize=8.5, color=TEXT_SECONDARY,
                    bbox=LABEL_BOX, zorder=6)
    for i, (s, color) in enumerate(zip(summaries, colors)):
        xs = [vals[i] for vals in table]
        ax.scatter(xs, range(len(terms)), s=80, color=color, edgecolor="white", linewidth=1.2, zorder=3 + i)
        mean = s["overall"]["mean_over_terms_pct"]
        ax.axvline(mean, color=color, linestyle=(0, (4, 2)), linewidth=1.4, zorder=1)
        handles.append(Line2D([], [], color=color, marker="o", markersize=9, markeredgecolor="white",
                              linestyle=(0, (4, 2)), linewidth=1.4, label=f"{s['label']} (mean {mean:.1f}%)"))

    ax.set_yticks(range(len(terms)), [pretty_term(t) for t in terms])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("accuracy (%)", color=TEXT)
    _style_axes(ax)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    ax.set_title(title or "BLiMP accuracy by linguistic term", loc="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_trend(summaries: list[dict], out_path, show_reference: bool = True):
    """Mean BLiMP accuracy (over the 13 terms) against training epoch."""
    pts = sorted((s["epoch"], s["overall"]["mean_over_terms_pct"]) for s in summaries if s.get("epoch") is not None)
    if len(pts) < 2:
        return None
    xs, ys = zip(*pts)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axhline(50, color=CHANCE, linestyle="--", linewidth=1.1, zorder=1)
    # a connecting line only with 3+ checkpoints: two points say nothing about the shape in between
    line = 2 if len(pts) >= 3 else 0
    ax.plot(xs, ys, color=BAR_COLOR, linewidth=line, marker="o", markersize=7, zorder=3, label="our model")
    for x, yv in pts:
        ref = ASSIGNMENT_REFERENCE_MEAN.get(x) if show_reference else None
        below = ref is not None and ref > yv and ref - yv < 4  # keep the label clear of the reference marker
        ax.annotate(f"{yv:.1f}", (x, yv), textcoords="offset points", xytext=(0, -15 if below else 8),
                    ha="center", fontsize=8.5, color=TEXT_SECONDARY)
    handles = [Line2D([], [], color=BAR_COLOR, linewidth=line, marker="o", markersize=7, label="our model"),
               Line2D([], [], color=CHANCE, linestyle="--", linewidth=1.1, label="chance (50%)")]
    if show_reference:
        rx = sorted(ASSIGNMENT_REFERENCE_MEAN)
        ax.scatter(rx, [ASSIGNMENT_REFERENCE_MEAN[e] for e in rx], marker="D", s=55, facecolor="white",
                   edgecolor=TEXT, linewidths=1.5, zorder=4)
        handles.append(Line2D([], [], marker="D", markersize=7, markerfacecolor="white", markeredgecolor=TEXT,
                              markeredgewidth=1.5, linestyle="none", label="assignment reference"))
    ax.set_xlabel("training epochs", color=TEXT)
    ax.set_ylabel("mean accuracy over terms (%)", color=TEXT)
    ax.set_xticks(sorted(set(xs) | (set(ASSIGNMENT_REFERENCE_MEAN) if show_reference else set())))
    lo = min(min(ys), 50) - 5
    hi = max(max(ys), max(ASSIGNMENT_REFERENCE_MEAN.values()) if show_reference else 0) + 5
    ax.set_ylim(max(0, lo), min(100, hi))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Mean BLiMP accuracy during pretraining", loc="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Redraw BLiMP figures from summary.json files.")
    parser.add_argument("summaries", nargs="+", help="summary.json files written by blimp_eval.py")
    parser.add_argument("--out-dir", default=None,
                        help="where to write the comparison figures (default: the folder above the first summary)")
    parser.add_argument("--no-reference", action="store_true",
                        help="don't overlay the assignment's reference numbers")
    args = parser.parse_args()

    summaries = [json.loads(Path(p).read_text()) for p in args.summaries]
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.summaries[0]).parent.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, s in zip(args.summaries, summaries):
        # per-checkpoint figure goes next to its summary.json
        ref = s.get("epoch") if s.get("epoch") in ASSIGNMENT_REFERENCE and not args.no_reference else None
        print("wrote", plot_by_term(s, Path(path).parent / "blimp_by_term.png", reference_epoch=ref))
    if len(summaries) > 1:
        print("wrote", plot_comparison(summaries, out_dir / "blimp_comparison_by_term.png"))
        trend = plot_trend(summaries, out_dir / "blimp_mean_vs_epoch.png", show_reference=not args.no_reference)
        if trend:
            print("wrote", trend)


if __name__ == "__main__":
    main()
