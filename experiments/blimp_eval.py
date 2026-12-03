"""Experiment 2: evaluate pretrained ATNLP-GPT checkpoints on the BLiMP benchmark.

For every minimal pair the model scores ``sentence_good`` and ``sentence_bad`` independently:
each sentence is prefixed with ``<bos>`` (as every training line is), the log probability of
each of its tokens given the tokens before it is collected, and the sentence score is the sum
of those log probabilities. A pair counts as correct when the good sentence scores strictly
higher than the bad one. Accuracy is averaged per paradigm (UID), then per linguistics term,
and the headline "mean" is the average over the 13 terms (as in the assignment figures).

Sentences are batched for speed, but each one sits in its own row with right padding. With
causal attention a token only sees itself and earlier tokens of the same row, so the padding
and the other rows cannot change a sentence's score: the result equals one forward pass per
sentence (``tests/test_blimp_eval.py`` checks this; ``--batch-size 1`` does it literally).

Example (from the repository root):

    python experiments/blimp_eval.py \
        --checkpoint checkpoints/epoch_1.pt checkpoints/epoch_10.pt --epochs 1 10
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from model_utils import (
    DEFAULT_TOKENIZER_PATH,
    EXPERIMENTS_DIR,
    BPETokenizer,
    load_model,
    pick_device,
    set_seed,
)
from blimp_data import DEFAULT_CACHE_DIR, load_blimp
from blimp_plots import (
    ASSIGNMENT_REFERENCE,
    plot_by_term,
    plot_comparison,
    plot_trend,
    pretty_term,
)

DEFAULT_OUT_DIR = EXPERIMENTS_DIR / "results" / "blimp"


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------

@torch.inference_mode()
def score_sentences(
    model: torch.nn.Module,
    token_ids: list[list[int]],
    bos_id: int,
    eos_id: int | None = None,
    pad_id: int = 0,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
    return_token_logprobs: bool = False,
    progress: bool = False,
):
    """Log probability of each sentence under the model.

    Each sentence ``w_1..w_n`` is scored as ``sum_i log p(w_i | <bos>, w_1..w_{i-1})``, plus
    ``log p(<eos> | ...)`` when ``eos_id`` is given.

    Returns ``(sums, counts)`` as numpy arrays (and a list of per-token log prob arrays when
    ``return_token_logprobs`` is set). ``counts`` is the number of scored tokens per sentence.
    """
    model.eval()
    max_len = model.position_embeddings.num_embeddings if hasattr(model, "position_embeddings") else None
    seqs = []
    for i, ids in enumerate(token_ids):
        if len(ids) == 0:
            raise ValueError(f"sentence {i} is empty after tokenisation")
        seq = [bos_id, *ids] + ([eos_id] if eos_id is not None else [])
        if max_len is not None and len(seq) - 1 > max_len:
            raise ValueError(f"sentence {i} has {len(seq) - 1} positions, more than the model's {max_len}")
        seqs.append(seq)

    sums = np.zeros(len(seqs), dtype=np.float64)
    counts = np.zeros(len(seqs), dtype=np.int64)
    token_lps: list = [None] * len(seqs) if return_token_logprobs else None

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))  # similar lengths -> less padding
    batches = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
    iterator = batches
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(batches, desc="scoring", unit="batch", leave=False)
        except ImportError:
            pass

    for idx in iterator:
        width = max(len(seqs[i]) for i in idx) - 1
        inputs = torch.full((len(idx), width), pad_id, dtype=torch.long)
        targets = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.bool)
        for row, i in enumerate(idx):
            s = seqs[i]
            n = len(s) - 1
            inputs[row, :n] = torch.tensor(s[:-1])
            targets[row, :n] = torch.tensor(s[1:])
            mask[row, :n] = True

        logits = model(inputs.to(device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        tok_lp = logprobs.gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1).cpu()
        tok_lp = tok_lp.masked_fill(~mask, 0.0)

        sums[idx] = tok_lp.double().sum(dim=-1).numpy()
        counts[idx] = mask.sum(dim=-1).numpy()
        if return_token_logprobs:
            for row, i in enumerate(idx):
                token_lps[i] = tok_lp[row, : counts[i]].numpy().copy()

    if return_token_logprobs:
        return sums, counts, token_lps
    return sums, counts


def evaluate_pairs(
    model,
    tokenizer: BPETokenizer,
    pairs: list[dict],
    device,
    batch_size: int = 128,
    append_eos: bool = False,
    score: str = "sum",
    keep_token_logprobs: bool = False,
    progress: bool = True,
):
    """Score every pair. Returns a list of per-pair result dicts (and per-sentence token log probs)."""
    sentences = sorted({p["sentence_good"].strip() for p in pairs} | {p["sentence_bad"].strip() for p in pairs})
    index = {s: i for i, s in enumerate(sentences)}
    token_ids = tokenizer.encode_batch(sentences)
    out = score_sentences(
        model, token_ids, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id if append_eos else None,
        pad_id=tokenizer.pad_id, device=device, batch_size=batch_size,
        return_token_logprobs=keep_token_logprobs, progress=progress,
    )
    sums, counts = out[0], out[1]

    results = []
    for p in pairs:
        g, b = index[p["sentence_good"].strip()], index[p["sentence_bad"].strip()]
        if score == "sum":
            sg, sb = sums[g], sums[b]
        elif score == "mean":
            sg, sb = sums[g] / counts[g], sums[b] / counts[b]
        else:
            raise ValueError(f"unknown score {score!r}")
        results.append({
            "UID": p["UID"],
            "linguistics_term": p["linguistics_term"],
            "field": p["field"],
            "pair_id": p["pair_id"],
            "sentence_good": p["sentence_good"],
            "sentence_bad": p["sentence_bad"],
            "logp_good": float(sums[g]),
            "logp_bad": float(sums[b]),
            "n_tokens_good": int(counts[g]),
            "n_tokens_bad": int(counts[b]),
            "correct": bool(sg > sb),
            "tie": bool(sg == sb),
        })

    token_logprobs = None
    if keep_token_logprobs:
        token_logprobs = {
            s: {"tokens": [tokenizer.decode([t]) for t in token_ids[i]] + (["<eos>"] if append_eos else []),
                "logprobs": [round(float(x), 5) for x in out[2][i]]}
            for s, i in index.items()
        }
    return results, token_logprobs


def summarise(results: list[dict]) -> dict:
    """Accuracy (%) per paradigm, per linguistics term (mean over its paradigms), per field, overall."""
    by_uid = defaultdict(list)
    uid_meta = {}
    for r in results:
        by_uid[r["UID"]].append(r["correct"])
        uid_meta[r["UID"]] = (r["linguistics_term"], r["field"])

    per_uid = {
        uid: {"linguistics_term": uid_meta[uid][0], "field": uid_meta[uid][1], "n_pairs": len(v),
              "accuracy_pct": 100.0 * float(np.mean(v))}
        for uid, v in sorted(by_uid.items())
    }

    def group(key):
        groups = defaultdict(list)
        for uid, info in per_uid.items():
            groups[info[key]].append(uid)
        return {
            name: {"n_paradigms": len(uids), "n_pairs": sum(per_uid[u]["n_pairs"] for u in uids),
                   "accuracy_pct": float(np.mean([per_uid[u]["accuracy_pct"] for u in uids]))}
            for name, uids in sorted(groups.items())
        }

    per_term = group("linguistics_term")
    per_field = group("field")
    overall = {
        "mean_over_terms_pct": float(np.mean([v["accuracy_pct"] for v in per_term.values()])),
        "mean_over_paradigms_pct": float(np.mean([v["accuracy_pct"] for v in per_uid.values()])),
        "pair_accuracy_pct": 100.0 * float(np.mean([r["correct"] for r in results])),
        "n_pairs": len(results),
        "n_ties": int(sum(r["tie"] for r in results)),
    }
    return {"per_term": per_term, "per_field": per_field, "per_uid": per_uid, "overall": overall}


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "run"


def write_pairs_csv(results: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def print_summary(summary: dict, reference_epoch: int | None) -> None:
    ref = ASSIGNMENT_REFERENCE.get(reference_epoch) if reference_epoch else None
    header = f"{'linguistics term':<28}{'acc (%)':>9}"
    if ref:
        header += f"{'assignment':>12}{'diff':>8}"
    print(header)
    print("-" * len(header))
    for term, info in summary["per_term"].items():
        line = f"{pretty_term(term):<28}{info['accuracy_pct']:>9.1f}"
        if ref and term in ref:
            line += f"{ref[term]:>12.1f}{info['accuracy_pct'] - ref[term]:>+8.1f}"
        print(line)
    o = summary["overall"]
    print("-" * len(header))
    print(f"{'mean over terms':<28}{o['mean_over_terms_pct']:>9.1f}")
    print(f"{'mean over 67 paradigms':<28}{o['mean_over_paradigms_pct']:>9.1f}")
    print(f"{'all pairs':<28}{o['pair_accuracy_pct']:>9.1f}   ({o['n_pairs']} pairs, {o['n_ties']} ties)")


def write_comparison_csv(summaries: list[dict], path: Path) -> None:
    terms = sorted(set().union(*(s["per_term"] for s in summaries)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["linguistics_term"] + [s["label"] for s in summaries])
        for t in terms:
            writer.writerow([t] + [f"{s['per_term'][t]['accuracy_pct']:.2f}" if t in s["per_term"] else ""
                                   for s in summaries])
        writer.writerow(["MEAN (over terms)"] + [f"{s['overall']['mean_over_terms_pct']:.2f}" for s in summaries])


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Experiment 2: BLiMP evaluation of pretrained ATNLP-GPT checkpoints.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", nargs="+", required=True, help="one or more checkpoint files")
    p.add_argument("--epochs", nargs="+", type=int, default=None,
                   help="number of training epochs behind each checkpoint (same order). Used for labels, "
                        "the mean-vs-epoch plot, and to compare with the assignment's 1- and 10-epoch figures")
    p.add_argument("--labels", nargs="+", default=None, help="display name for each checkpoint")
    p.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_PATH), help="tokenizer.json from 2.trainTokenizer.py")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="where results and figures go")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.add_argument("--batch-size", type=int, default=128, help="sentences per forward pass (1 = one pass each)")
    p.add_argument("--score", choices=["sum", "mean"], default="sum",
                   help="compare total sentence log prob (standard BLiMP) or the per-token mean")
    p.add_argument("--append-eos", action="store_true",
                   help="also score <eos> after each sentence (training lines end with <eos>)")
    p.add_argument("--no-reference", action="store_true",
                   help="don't overlay the assignment's reference numbers on the figures")
    p.add_argument("--save-token-logprobs", action="store_true",
                   help="also write every sentence's per-token log probs to token_logprobs.jsonl")
    g = p.add_argument_group("BLiMP data")
    g.add_argument("--blimp-dir", default=str(DEFAULT_CACHE_DIR), help="cache folder for the 67 BLiMP .jsonl files")
    g.add_argument("--blimp-source", choices=["auto", "cache", "github", "hf"], default="auto")
    g.add_argument("--limit-per-uid", type=int, default=None, help="only the first N pairs per paradigm (smoke test)")
    g = p.add_argument_group("model (only needed if the checkpoint does not store it)")
    g.add_argument("--num-heads", type=int, default=None, help="attention heads (assignment: 8)")
    g.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    n = len(args.checkpoint)
    for name in ("epochs", "labels"):
        value = getattr(args, name)
        if value is not None and len(value) != n:
            p.error(f"--{name} needs one value per checkpoint ({n})")
    return args


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    set_seed(args.seed)
    device = pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = BPETokenizer(args.tokenizer)
    pairs = load_blimp(args.blimp_dir, source=args.blimp_source, limit_per_uid=args.limit_per_uid)
    print(f"BLiMP: {len(pairs)} pairs, {len({p['UID'] for p in pairs})} paradigms, "
          f"{len({p['linguistics_term'] for p in pairs})} linguistics terms | device: {device}")

    overrides = {"num_heads": args.num_heads} if args.num_heads else None
    summaries = []
    for i, ckpt in enumerate(args.checkpoint):
        epoch = args.epochs[i] if args.epochs else None
        label = args.labels[i] if args.labels else (
            f"{epoch} epoch{'s' if epoch != 1 else ''}" if epoch is not None else Path(ckpt).stem)
        run_dir = out_dir / slugify(f"epoch_{epoch}" if epoch is not None and not args.labels else label)
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== {label}  ({ckpt})")
        model, info = load_model(ckpt, device=device, overrides=overrides)
        if model.token_embeddings.num_embeddings != tokenizer.vocab_size:
            print(f"warning: model vocab ({model.token_embeddings.num_embeddings}) != tokenizer vocab "
                  f"({tokenizer.vocab_size}); is this the tokenizer the model was trained with?", file=sys.stderr)

        start = time.time()
        results, token_lps = evaluate_pairs(
            model, tokenizer, pairs, device, batch_size=args.batch_size, append_eos=args.append_eos,
            score=args.score, keep_token_logprobs=args.save_token_logprobs,
        )
        elapsed = time.time() - start

        summary = summarise(results)
        summary.update({
            "label": label,
            "epoch": epoch,
            "checkpoint": str(Path(ckpt).resolve()),
            "checkpoint_epoch_field": info["epoch"],
            "model_config": {k: v for k, v in info["config"].items()},
            "settings": {"score": args.score, "bos_prefix": True, "append_eos": args.append_eos,
                         "limit_per_uid": args.limit_per_uid, "tokenizer": str(Path(args.tokenizer).resolve())},
            "seconds": round(elapsed, 1),
        })
        summary = {k: summary[k] for k in ("label", "epoch", "overall", "per_term", "per_field", "per_uid",
                                           "checkpoint", "checkpoint_epoch_field", "model_config",
                                           "settings", "seconds")}

        write_pairs_csv(results, run_dir / "pairs.csv")
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        if token_lps is not None:
            with open(run_dir / "token_logprobs.jsonl", "w", encoding="utf-8") as f:
                for sentence, d in token_lps.items():
                    f.write(json.dumps({"sentence": sentence, **d}) + "\n")

        reference_epoch = epoch if (epoch in ASSIGNMENT_REFERENCE and not args.no_reference) else None
        plot_by_term(summary, run_dir / "blimp_by_term.png", reference_epoch=reference_epoch)
        print_summary(summary, reference_epoch)
        print(f"({elapsed:.0f}s) results in {run_dir}")
        summaries.append(summary)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(summaries) > 1:
        plot_comparison(summaries, out_dir / "blimp_comparison_by_term.png")
        write_comparison_csv(summaries, out_dir / "blimp_comparison_by_term.csv")
        plot_trend(summaries, out_dir / "blimp_mean_vs_epoch.png", show_reference=not args.no_reference)
        print(f"\ncomparison figures and table in {out_dir}")
    return summaries


if __name__ == "__main__":
    main()
