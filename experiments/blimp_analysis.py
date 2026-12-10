from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from blimp_plots import (  # noqa: E402
    ASSIGNMENT_REFERENCE, ASSIGNMENT_REFERENCE_MEAN, CHANCE, GRID, TEXT, TEXT_SECONDARY, _ordinal_colors,
    pretty_term,
)
from model_utils import EXPERIMENTS_DIR  # noqa: E402

DEFAULT_RESULTS = EXPERIMENTS_DIR / "results" / "blimp"


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def load_run(run_dir: Path) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    pairs = []
    with open(run_dir / "pairs.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["logp_good"] = float(r["logp_good"])
            r["logp_bad"] = float(r["logp_bad"])
            r["n_tokens_good"] = int(r["n_tokens_good"])
            r["n_tokens_bad"] = int(r["n_tokens_bad"])
            r["correct"] = r["correct"] == "True"
            r["pair_id"] = int(r["pair_id"])
            pairs.append(r)
    token_lps = None
    tl_path = run_dir / "token_logprobs.jsonl"
    if tl_path.exists():
        token_lps = {}
        with open(tl_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                token_lps[d["sentence"]] = d
    return {"dir": run_dir, "summary": summary, "pairs": pairs, "token_logprobs": token_lps}


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion, in %."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return 100 * (centre - half), 100 * (centre + half)


def mcnemar(first: list[bool], last: list[bool]) -> dict:
    """McNemar test (continuity-corrected) for paired right/wrong outcomes on the same pairs."""
    b = sum(1 for x, y in zip(first, last) if x and not y)  # right -> wrong
    c = sum(1 for x, y in zip(first, last) if not x and y)  # wrong -> right
    if b + c == 0:
        return {"right_to_wrong": b, "wrong_to_right": c, "p_value": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = math.erfc(math.sqrt(chi2 / 2))  # survival function of chi2 with 1 df
    return {"right_to_wrong": b, "wrong_to_right": c, "p_value": p}


def term_accuracy(pairs: list[dict], key=lambda r: r["correct"]) -> dict:
    """Accuracy (%) per term as blimp_eval.summarise does it: mean over the term's paradigms."""
    by_uid = defaultdict(list)
    uid_term = {}
    for r in pairs:
        by_uid[r["UID"]].append(key(r))
        uid_term[r["UID"]] = r["linguistics_term"]
    by_term = defaultdict(list)
    for uid, vals in by_uid.items():
        by_term[uid_term[uid]].append(100 * np.mean(vals))
    return {t: float(np.mean(v)) for t, v in sorted(by_term.items())}


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1])


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------

def key_of(r: dict) -> tuple:
    return (r["UID"], r["pair_id"])


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fmt(x, nd=1, signed=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def term_table(runs: list[dict], out_dir: Path) -> list[dict]:
    first, last = runs[0], runs[-1]
    first_by_key = {key_of(r): r for r in first["pairs"]}
    terms = sorted(first["summary"]["per_term"])
    rows = []
    for t in terms:
        row = {"term": t,
               "n_paradigms": first["summary"]["per_term"][t]["n_paradigms"],
               "n_pairs": first["summary"]["per_term"][t]["n_pairs"]}
        for run in runs:
            label = f"epoch_{run['summary']['epoch']}"
            acc = run["summary"]["per_term"][t]["accuracy_pct"]
            term_pairs = [r for r in run["pairs"] if r["linguistics_term"] == t]
            lo, hi = wilson_interval(sum(r["correct"] for r in term_pairs), len(term_pairs))
            ref = ASSIGNMENT_REFERENCE.get(run["summary"]["epoch"], {}).get(t)
            row[f"{label}_acc"] = acc
            row[f"{label}_ci_low"] = lo
            row[f"{label}_ci_high"] = hi
            row[f"{label}_assignment"] = ref
            row[f"{label}_diff_vs_assignment"] = acc - ref if ref is not None else None
        last_pairs = [r for r in last["pairs"] if r["linguistics_term"] == t]
        test = mcnemar([first_by_key[key_of(r)]["correct"] for r in last_pairs], [r["correct"] for r in last_pairs])
        row["change"] = row[f"epoch_{last['summary']['epoch']}_acc"] - row[f"epoch_{first['summary']['epoch']}_acc"]
        row.update(test)
        rows.append(row)

    header = list(rows[0].keys())
    write_csv(out_dir / "term_table.csv", header, [[row[h] for h in header] for row in rows])

    # Markdown version for the report
    e0, e1 = first["summary"]["epoch"], last["summary"]["epoch"]
    lines = [f"| linguistic term | pairs | epoch {e0} | assignment | diff | epoch {e1} | assignment | diff | change | p (McNemar) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {pretty_term(row['term'])} | {row['n_pairs']} | {fmt(row[f'epoch_{e0}_acc'])} | "
            f"{fmt(row[f'epoch_{e0}_assignment'])} | {fmt(row[f'epoch_{e0}_diff_vs_assignment'], signed=True)} | "
            f"{fmt(row[f'epoch_{e1}_acc'])} | {fmt(row[f'epoch_{e1}_assignment'])} | "
            f"{fmt(row[f'epoch_{e1}_diff_vs_assignment'], signed=True)} | {fmt(row['change'], signed=True)} | "
            f"{row['p_value']:.1e} |")
    m0, m1 = first["summary"]["overall"]["mean_over_terms_pct"], last["summary"]["overall"]["mean_over_terms_pct"]
    r0, r1 = ASSIGNMENT_REFERENCE_MEAN.get(e0), ASSIGNMENT_REFERENCE_MEAN.get(e1)
    lines.append(f"| **mean over terms** | {first['summary']['overall']['n_pairs']} | **{m0:.1f}** | {fmt(r0)} | "
                 f"{fmt(m0 - r0 if r0 else None, signed=True)} | **{m1:.1f}** | {fmt(r1)} | "
                 f"{fmt(m1 - r1 if r1 else None, signed=True)} | {m1 - m0:+.1f} | |")
    (out_dir / "term_table.md").write_text("\n".join(lines) + "\n")
    return rows


def paradigm_table(runs: list[dict], out_dir: Path) -> list[dict]:
    first, last = runs[0], runs[-1]
    first_by_key = {key_of(r): r for r in first["pairs"]}
    rows = []
    for uid, info in last["summary"]["per_uid"].items():
        a0 = first["summary"]["per_uid"][uid]["accuracy_pct"]
        a1 = info["accuracy_pct"]
        uid_pairs = [r for r in last["pairs"] if r["UID"] == uid]
        test = mcnemar([first_by_key[key_of(r)]["correct"] for r in uid_pairs], [r["correct"] for r in uid_pairs])
        rows.append({"UID": uid, "term": info["linguistics_term"], "field": info["field"],
                     "first_acc": a0, "last_acc": a1, "change": a1 - a0, **test})
    rows.sort(key=lambda r: r["change"])
    header = list(rows[0].keys())
    write_csv(out_dir / "paradigm_table.csv", header, [[r[h] for h in header] for r in rows])
    return rows


def length_bias(runs: list[dict], out_dir: Path) -> list[dict]:
    """Accuracy split by the token-length difference between the good and the bad sentence."""
    rows = []
    for run in runs:
        groups = {"good shorter": [], "same length": [], "good longer": []}
        prefers_shorter = []
        for r in run["pairs"]:
            d = r["n_tokens_good"] - r["n_tokens_bad"]
            g = "same length" if d == 0 else ("good shorter" if d < 0 else "good longer")
            groups[g].append(r["correct"])
            if d != 0:
                chose_good = r["correct"]
                good_is_shorter = d < 0
                prefers_shorter.append(chose_good == good_is_shorter)
        for g, vals in groups.items():
            rows.append({"run": run["summary"]["label"], "group": g, "n_pairs": len(vals),
                         "accuracy_pct": 100 * float(np.mean(vals)) if vals else float("nan")})
        rows.append({"run": run["summary"]["label"], "group": "picks the shorter sentence (when lengths differ)",
                     "n_pairs": len(prefers_shorter), "accuracy_pct": 100 * float(np.mean(prefers_shorter))})
    write_csv(out_dir / "length_bias.csv", ["run", "group", "n_pairs", "pct"],
              [[r["run"], r["group"], r["n_pairs"], f"{r['accuracy_pct']:.2f}"] for r in rows])
    return rows


def first_word_split(runs: list[dict], out_dir: Path) -> list[dict]:
    """Accuracy for pairs whose sentences start with the same token vs. a different one.

    The first token is predicted from <bos> alone. In BabyLM a line often starts with a CHILDES
    speaker tag (*CHI:, *MOT:, ...), so a sentence-initial word is scored in an unusual context.
    """
    rows = []
    for run in runs:
        if run["token_logprobs"] is None:
            continue
        groups = {"same first token": [], "different first token": []}
        for r in run["pairs"]:
            g = run["token_logprobs"][r["sentence_good"].strip()]["tokens"][0]
            b = run["token_logprobs"][r["sentence_bad"].strip()]["tokens"][0]
            groups["same first token" if g == b else "different first token"].append(r["correct"])
        for name, vals in groups.items():
            rows.append({"run": run["summary"]["label"], "group": name, "n_pairs": len(vals),
                         "accuracy_pct": 100 * float(np.mean(vals))})
    if rows:
        write_csv(out_dir / "first_token_split.csv", ["run", "group", "n_pairs", "pct"],
                  [[r["run"], r["group"], r["n_pairs"], f"{r['accuracy_pct']:.2f}"] for r in rows])
    return rows


def scoring_variants(runs: list[dict], eos_runs: list[dict] | None, out_dir: Path) -> dict:
    """Per-term accuracy under alternative scoring rules (same models, same pairs)."""
    variants = {}
    for run in runs:
        e = run["summary"]["epoch"]
        variants[f"epoch_{e} sum (main)"] = term_accuracy(run["pairs"])
        variants[f"epoch_{e} mean per token"] = term_accuracy(
            run["pairs"], key=lambda r: r["logp_good"] / r["n_tokens_good"] > r["logp_bad"] / r["n_tokens_bad"])
    for run in eos_runs or []:
        variants[f"epoch_{run['summary']['epoch']} sum + <eos>"] = term_accuracy(run["pairs"])
    terms = sorted(next(iter(variants.values())))
    names = list(variants)
    rows = [[t] + [f"{variants[n][t]:.2f}" for n in names] for t in terms]
    rows.append(["MEAN (over terms)"] + [f"{np.mean(list(variants[n].values())):.2f}" for n in names])
    write_csv(out_dir / "scoring_variants.csv", ["linguistics_term"] + names, rows)
    return variants


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

def plot_paradigm_change(runs: list[dict], out_path: Path) -> None:
    first, last = runs[0]["summary"], runs[-1]["summary"]
    uids = sorted(last["per_uid"], key=lambda u: (last["per_uid"][u]["linguistics_term"], u))
    colors = _ordinal_colors(2)
    fig, ax = plt.subplots(figsize=(10, 0.21 * len(uids) + 1.6))
    ax.axvline(50, color=CHANCE, linestyle="--", linewidth=1.1, zorder=1)
    prev_term = None
    for row, uid in enumerate(uids):
        a0, a1 = first["per_uid"][uid]["accuracy_pct"], last["per_uid"][uid]["accuracy_pct"]
        ax.plot([a0, a1], [row, row], color="#cfcfcf", linewidth=2, zorder=2, solid_capstyle="round")
        ax.scatter([a0], [row], s=30, color=colors[0], edgecolor="white", linewidth=0.8, zorder=3, clip_on=False)
        ax.scatter([a1], [row], s=30, color=colors[1], edgecolor="white", linewidth=0.8, zorder=4, clip_on=False)
        term = last["per_uid"][uid]["linguistics_term"]
        if term != prev_term and row:
            ax.axhline(row - 0.5, color=GRID, linewidth=1, zorder=0)
        prev_term = term
    ax.set_yticks(range(len(uids)), [f"{u}  ({pretty_term(last['per_uid'][u]['linguistics_term'])})" for u in uids],
                  fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_ylim(len(uids) - 0.5, -0.5)
    ax.set_xlabel("accuracy (%)", color=TEXT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color=c, marker="o", linestyle="none", markersize=7, markeredgecolor="white",
                      label=s["label"]) for c, s in zip(colors, (first, last))]
    handles.append(Line2D([], [], color=CHANCE, linestyle="--", linewidth=1.1, label="chance (50%)"))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
    ax.set_title("BLiMP accuracy per paradigm", loc="left", fontsize=12, color=TEXT, pad=24)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_length_bias(rows: list[dict], out_path: Path) -> None:
    groups = ["good shorter", "same length", "good longer"]
    runs = list(dict.fromkeys(r["run"] for r in rows))
    colors = _ordinal_colors(len(runs))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    h = 0.8 / len(runs)
    for i, (run, color) in enumerate(zip(runs, colors)):
        vals = [next(r for r in rows if r["run"] == run and r["group"] == g) for g in groups]
        ys = [k - 0.4 + h * (i + 0.5) for k in range(len(groups))]
        ax.barh(ys, [v["accuracy_pct"] for v in vals], height=h * 0.9, color=color, zorder=2, label=run)
        for y, v in zip(ys, vals):
            ax.text(v["accuracy_pct"] + 1, y, f"{v['accuracy_pct']:.1f}", va="center", fontsize=8.5,
                    color=TEXT_SECONDARY)
    n = {g: next(r for r in rows if r["run"] == runs[0] and r["group"] == g)["n_pairs"] for g in groups}
    ax.set_yticks(range(len(groups)), [f"{g}\n({n[g]:,} pairs)" for g in groups])
    ax.invert_yaxis()
    ax.axvline(50, color=CHANCE, linestyle="--", linewidth=1.1, zorder=3)
    ax.set_xlim(0, 100)
    ax.set_xlabel("accuracy (%)", color=TEXT)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Accuracy by length of the good vs. the bad sentence", loc="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Examples
# --------------------------------------------------------------------------------------

def _diff_span(a: list[str], b: list[str]) -> tuple[int, int, int]:
    """Common prefix length and the lengths of the differing middle parts of two token lists."""
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    return i, len(a) - j, len(b) - j


def examples(runs: list[dict], uids: list[str], out_path: Path, per_uid: int = 1) -> None:
    if any(run["token_logprobs"] is None for run in runs):
        return
    lines = ["# Example minimal pairs\n",
             "Log probabilities (natural log) of the tokens where the two sentences differ, and the total "
             "sentence score. Higher (closer to 0) means the model finds it more likely. ✓ = the model "
             "prefers the grammatical sentence. The totals include every token: the shared words after "
             "the difference can also score differently, because their context is different.\n"]
    last = runs[-1]
    first_by_key = {key_of(r): r for r in runs[0]["pairs"]}
    for uid in uids:
        # show a pair that moved the same way as the paradigm as a whole
        improved = (last["summary"]["per_uid"][uid]["accuracy_pct"]
                    >= runs[0]["summary"]["per_uid"][uid]["accuracy_pct"])
        candidates = [r for r in last["pairs"] if r["UID"] == uid
                      and r["correct"] == improved and first_by_key[key_of(r)]["correct"] != improved]
        candidates = candidates or [r for r in last["pairs"] if r["UID"] == uid]
        candidates.sort(key=lambda r: abs(r["n_tokens_good"] - r["n_tokens_bad"]) * 100 + r["n_tokens_good"])
        for r in candidates[:per_uid]:
            lines.append(f"## {uid} ({pretty_term(r['linguistics_term'])})\n")
            lines.append(f"- good: *{r['sentence_good']}*\n- bad: *{r['sentence_bad']}*\n")
            lines.append("| run | differing tokens (good) | differing tokens (bad) | sentence log prob good / bad | |")
            lines.append("|---|---|---|---|---|")
            for run in runs:
                tg = run["token_logprobs"][r["sentence_good"].strip()]
                tb = run["token_logprobs"][r["sentence_bad"].strip()]
                start, end_g, end_b = _diff_span(tg["tokens"], tb["tokens"])
                end_g = max(end_g, start + 1)
                end_b = max(end_b, start + 1)

                def show(d, s, e):
                    return " ".join(f"`{t.strip() or t}` {lp:.2f}" for t, lp in
                                    zip(d["tokens"][s:e], d["logprobs"][s:e]))
                pr = next(p for p in run["pairs"] if key_of(p) == key_of(r))
                mark = "✓" if pr["correct"] else "✗"
                lines.append(f"| {run['summary']['label']} | {show(tg, start, end_g)} | {show(tb, start, end_b)} | "
                             f"{pr['logp_good']:.2f} / {pr['logp_bad']:.2f} | {mark} |")
            lines.append("")
    out_path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Analyse BLiMP results written by blimp_eval.py.")
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    p.add_argument("--runs", nargs="+", default=["epoch_1", "epoch_10"],
                   help="run folders inside --results-dir, earliest first")
    p.add_argument("--eos-dir", default=None, help="results dir of a blimp_eval.py --append-eos run (same run names)")
    p.add_argument("--example-uids", nargs="+", default=[
        "anaphor_gender_agreement", "determiner_noun_agreement_2", "regular_plural_subject_verb_agreement_1",
        "ellipsis_n_bar_1", "wh_island", "existential_there_quantifiers_1"])
    args = p.parse_args()

    results = Path(args.results_dir)
    out_dir = results / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [load_run(results / r) for r in args.runs]
    eos_runs = None
    if args.eos_dir:
        eos_runs = [load_run(Path(args.eos_dir) / r) for r in args.runs]

    term_table(runs, out_dir)
    paradigms = paradigm_table(runs, out_dir)
    lengths = length_bias(runs, out_dir)
    first_tok = first_word_split(runs, out_dir)
    variants = scoring_variants(runs, eos_runs, out_dir)
    plot_paradigm_change(runs, out_dir / "paradigm_change.png")
    plot_length_bias(lengths, out_dir / "length_bias.png")
    examples(runs, args.example_uids, out_dir / "examples.md")

    # Console summary
    print((out_dir / "term_table.md").read_text())
    for run in runs:
        e = run["summary"]["epoch"]
        ref = ASSIGNMENT_REFERENCE.get(e)
        if ref:
            ours = [run["summary"]["per_term"][t]["accuracy_pct"] for t in sorted(ref)]
            theirs = [ref[t] for t in sorted(ref)]
            print(f"epoch {e}: Pearson r with assignment per-term numbers = {pearson(ours, theirs):.2f}, "
                  f"mean absolute difference = {np.mean(np.abs(np.subtract(ours, theirs))):.1f} points")
        o = run["summary"]["overall"]
        below = sum(1 for v in run["summary"]["per_uid"].values() if v["accuracy_pct"] < 50)
        print(f"epoch {e}: mean over 67 paradigms {o['mean_over_paradigms_pct']:.1f}, all pairs "
              f"{o['pair_accuracy_pct']:.1f}, paradigms below 50%: {below}")
    first, last = runs[0], runs[-1]
    fb = {key_of(r): r["correct"] for r in first["pairs"]}
    t = mcnemar([fb[key_of(r)] for r in last["pairs"]], [r["correct"] for r in last["pairs"]])
    print(f"all pairs: {t['wrong_to_right']} wrong->right, {t['right_to_wrong']} right->wrong, p={t['p_value']:.1e}")
    print("\nlargest gains:", [(r["UID"], round(r["change"], 1)) for r in paradigms[::-1][:8]])
    print("largest drops:", [(r["UID"], round(r["change"], 1)) for r in paradigms[:8]])
    print("\nlength split:")
    for r in lengths:
        print(f"  {r['run']:<10} {r['group']:<50} {r['n_pairs']:>6}  {r['accuracy_pct']:.1f}")
    print("\nfirst token split:")
    for r in first_tok:
        print(f"  {r['run']:<10} {r['group']:<50} {r['n_pairs']:>6}  {r['accuracy_pct']:.1f}")
    print("\nscoring variants (mean over terms):")
    for name, accs in variants.items():
        print(f"  {name:<28} {np.mean(list(accs.values())):.1f}")
    print(f"\nwrote tables and figures to {out_dir}")


if __name__ == "__main__":
    main()
