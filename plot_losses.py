"""
Plot training / validation loss against the optimizer step (like the assignment figures).

    python plot_losses.py                                   # all epochs
    python plot_losses.py --max_epoch 1 --skip_step0 --out results/loss_epoch1.png

Train with   python train.py --log_every 1 --eval_every 500
to get the training loss of every optimizer step and validation every 500 steps.
With --val_mode sentence/both a sentence-level validation curve is drawn too.
"""

import argparse
import json

SERIES = {  # split name in the log -> (label, color, marker)
    "train": ("training loss", "tab:blue", None),
    "val": ("validation loss (packed blocks)", "tab:orange", "o"),
    "val_sentence": ("validation loss (single sentences)", "tab:green", "s"),
}


def plot_losses(log_path, out_path, max_epoch=None, title=None, skip_step0=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = {k: [] for k in SERIES}
    with open(log_path) as f:
        for line in f:
            r = json.loads(line)
            if max_epoch is not None and r["epoch"] > max_epoch + 1e-9:
                continue
            if skip_step0 and r["step"] == 0:
                continue
            points.setdefault(r["split"], []).append((r["step"], r["loss"]))

    # if only one validation curve exists, give it the plain label
    only_one_val = sum(bool(points.get(k)) for k in ("val", "val_sentence")) == 1

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for split, (label, color, marker) in SERIES.items():
        pts = points.get(split)
        if not pts:
            continue
        if split != "train" and only_one_val:
            label = "validation loss"
        s, l = min(pts, key=lambda p: p[1])
        label = f"{label} (min {l:.3f} at step {s})"
        if split == "train":
            ax.plot(*zip(*pts), color=color, lw=0.8, label=label)
        else:
            ax.plot(*zip(*pts), color=color, lw=1.5, marker=marker, ms=4, label=label)
        # star at the minimum, as in the reference plots
        ax.plot(s, l, marker="*", ms=12, color=color, mec="black", zorder=5)

    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy loss")
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="results/loss_log.jsonl")
    ap.add_argument("--out", default="results/loss_curves.png")
    ap.add_argument("--max_epoch", type=float, default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--skip_step0", action="store_true",
                    help="hide the validation loss of the untrained model (step 0)")
    a = ap.parse_args()
    plot_losses(a.log, a.out, a.max_epoch, a.title, a.skip_step0)
