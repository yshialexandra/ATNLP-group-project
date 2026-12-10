"""
Experiment 1: pretrain the GPT2 model (transformer.py) on BabyLM-Strict-Small.

Uses the existing tokenizer.json and data loader (dataLoaderLM.load_data).

    python train.py --epochs 10
    python train.py --epochs 10 --resume checkpoints/epoch_3.pt   # continue a stopped run

Writes:
    checkpoints/epoch_{k}.pt     model + optimizer state after every epoch
    results/loss_log.jsonl       train loss every --log_every steps,
                                 validation loss every --eval_every steps and at each epoch end

Validation (--val_mode):
    packed    dev lines packed into 256-token blocks, batched like training (default)
    sentence  every dev line scored on its own: <bos> line <eos> (sentenceEval.py)
    both      log both curves
    results/loss_curves.png      train + validation loss curves
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset

from dataLoaderLM import load_data, load_tokenizer
from loadData import load_split
from sentenceEval import evaluate_sentences, make_sentence_loader
from plot_losses import plot_losses
from transformer import GPT2

# ATNLP-GPT hyperparameters (assignment description)
EMB_DIM = 512
N_LAYERS = 4
N_HEADS = 8
MAX_SEQUENCE_LENGTH = 256
DROPOUT = 0.1
VOCAB_SIZE = 8000
BATCH_SIZE = 32
LEARNING_RATE = 3e-4
GRAD_CLIP = 1.0
SEED = 42

DATASET = "BabyLM-community/BabyLM-2026-Strict-Small"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Average cross-entropy per token over a whole loader."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)
        logits = model(x)
        loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
    model.train()
    return total_loss / total_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=500, help="steps between validation evals")
    ap.add_argument("--log_every", type=int, default=1, help="steps between train-loss logs (1 = every optimizer step)")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--checkpoint_dir", default="checkpoints")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--val_mode", choices=["packed", "sentence", "both"], default="packed",
                    help="how the validation loss is computed (see top of file)")
    args = ap.parse_args()

    set_seed(SEED)
    device = get_device()
    print("device:", device)

    # ---- data (existing tokenizer + packed data loaders) ----
    tokenizer = load_tokenizer(args.tokenizer)
    assert len(tokenizer) == VOCAB_SIZE, f"tokenizer has {len(tokenizer)} tokens, expected {VOCAB_SIZE}"
    dataset = load_dataset(DATASET)
    train_dl, val_dl, test_dl = load_data(dataset, tokenizer,
                                          max_sequence_length=MAX_SEQUENCE_LENGTH,
                                          batch_size=BATCH_SIZE)
    steps_per_epoch = len(train_dl)
    print(f"{steps_per_epoch:,} train steps/epoch, {len(val_dl):,} validation batches")

    sent_val_dl = None
    if args.val_mode in ("sentence", "both"):
        _, dev_lines, _ = load_split(dataset)           # same dev lines as val_dl
        sent_val_dl = make_sentence_loader(dev_lines, tokenizer, MAX_SEQUENCE_LENGTH)
        print(f"sentence-level validation: {len(sent_val_dl.dataset):,} sentences "
              f"in {len(sent_val_dl):,} batches")

    # ---- model ----
    model = GPT2(vocab_size=VOCAB_SIZE, emb_dim=EMB_DIM, num_layers=N_LAYERS,
                 num_heads=N_HEADS, dropout=DROPOUT, max_len=MAX_SEQUENCE_LENGTH).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    log_path = os.path.join(args.results_dir, "loss_log.jsonl")

    def log(rec):
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def validate(step):
        """Compute + log the validation loss(es); return the one to print."""
        epoch_frac = step / steps_per_epoch
        out = None
        if args.val_mode in ("packed", "both"):
            out = evaluate(model, val_dl, criterion, device)
            log(dict(split="val", step=step, epoch=epoch_frac, loss=out))
        if args.val_mode in ("sentence", "both"):
            sent = evaluate_sentences(model, sent_val_dl, device)
            log(dict(split="val_sentence", step=step, epoch=epoch_frac, loss=sent))
            if out is None:
                out = sent
            else:
                print(f"    sentence-level val_loss {sent:.4f}")
        return out

    start_epoch, step = 1, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch, step = ckpt["epoch"] + 1, ckpt["step"]
        print(f"resumed from {args.resume} (epoch {ckpt['epoch']}, step {step})")
    else:
        open(log_path, "w").close()
        val0 = validate(0)                                   # untrained model
        print(f"step 0 | val_loss {val0:.4f} (uniform guess = ln {VOCAB_SIZE} = "
              f"{math.log(VOCAB_SIZE):.2f})")

    # ---- training ----
    model.train()
    val_loss = float("nan")
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        run_loss, run_n, n_tokens = 0.0, 0, 0

        for batch in train_dl:
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)

            logits = model(x)                                  # (B, T, V)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            step += 1
            run_loss += loss.item()
            run_n += 1
            n_tokens += x.numel()

            if step % args.log_every == 0:
                log(dict(split="train", step=step, epoch=step / steps_per_epoch,
                         loss=run_loss / run_n))
                run_loss, run_n = 0.0, 0

            if step % args.eval_every == 0:
                val_loss = validate(step)
                tps = n_tokens / (time.time() - t0)
                print(f"epoch {epoch} | step {step} | train_loss {loss.item():.4f} "
                      f"| val_loss {val_loss:.4f} | {tps:,.0f} tok/s")

        # end of epoch: validation loss + checkpoint
        if step % args.eval_every != 0:
            val_loss = validate(step)

        ckpt_path = os.path.join(args.checkpoint_dir, f"epoch_{epoch}.pt")
        torch.save(dict(model_state_dict=model.state_dict(),
                        optimizer_state_dict=optimizer.state_dict(),
                        epoch=epoch, step=step), ckpt_path)
        print(f"== epoch {epoch} done in {(time.time() - t0) / 60:.1f} min "
              f"| val_loss {val_loss:.4f} | saved {ckpt_path}")

        plot_losses(log_path, os.path.join(args.results_dir, "loss_curves.png"))

    if test_dl is not None:
        test_loss = evaluate(model, test_dl, criterion, device)
        print(f"training finished | test_loss {test_loss:.4f} "
              f"| test perplexity {math.exp(test_loss):.1f}")
    else:
        print(f"training finished | final val_loss {val_loss:.4f} "
              f"| val perplexity {math.exp(val_loss):.1f}")


if __name__ == "__main__":
    main()
