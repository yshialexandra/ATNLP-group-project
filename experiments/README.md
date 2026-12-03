# Experiments

## Experiment 2: BLiMP evaluation

Evaluates pretrained ATNLP-GPT checkpoints (`transformer.GPT2`) on the 67,000 minimal pairs of
the English [BLiMP benchmark](https://aclanthology.org/2020.tacl-1.25/) and reports accuracy per
linguistic term, in the same layout as the figures in the assignment description.

### How a pair is scored

1. Both sentences are tokenised with the project's byte-level BPE tokenizer (`tokenizer.json`).
2. Each sentence gets `<bos>` in front, the same way every training line starts with `<bos>`, and
   goes through the model on its own. The sentence score is the sum of
   `log p(token | <bos>, earlier tokens)` over all its tokens.
3. The pair counts as correct when `sentence_good` scores strictly higher than `sentence_bad`.
4. Accuracy is averaged over the 1,000 pairs of each paradigm, then over the paradigms of each
   of the 13 linguistic terms. The "mean" line is the average over the 13 terms; this matches
   the assignment figures (58.7% after 1 epoch, 68.2% after 10).

Sentences are batched for speed, but each one has its own row with padding after it. Because
attention is causal, a token can never see the padding or another sentence, so the scores are the
same as one forward pass per sentence. `tests/test_blimp_eval.py` checks this, and
`--batch-size 1` runs one pass per sentence if you want it literally.

### Setup

From the repository root (inside the project's virtual environment):

```bash
pip install -r requirements.txt -r experiments/requirements.txt
```

BLiMP is downloaded on the first run (67 small files from the original GitHub release, falling back
to the Hugging Face copy `nyu-mll/blimp`) and cached in `experiments/data/blimp/`.

### What it needs from training (Experiment 1)

One checkpoint after epoch 1 and one after epoch 10. Any of these formats works:

```python
# recommended: stores the model settings, so nothing has to be passed on the command line
from experiments.model_utils import save_checkpoint, DEFAULT_MODEL_CONFIG
save_checkpoint(f"checkpoints/epoch_{epoch}.pt", model, DEFAULT_MODEL_CONFIG, optimizer, epoch=epoch)

# also fine
torch.save({"model_state_dict": model.state_dict(), "config": {...}, "epoch": epoch}, path)
torch.save(model.state_dict(), path)   # then pass --num-heads if it is not 8
torch.save(model, path)
```

Model sizes (vocabulary, embedding size, layers, context length) are read from the weights.
Only the number of attention heads has to come from the checkpoint's config or `--num-heads`
(default 8, as in the assignment). Prefixes added by `torch.compile` or `DataParallel` are removed
automatically. Evaluate with the same `tokenizer.json` the model was trained with.

### Running it

```bash
# both checkpoints: per-checkpoint figures, plus comparison figures across them
python experiments/blimp_eval.py \
    --checkpoint checkpoints/epoch_1.pt checkpoints/epoch_10.pt --epochs 1 10

# one checkpoint
python experiments/blimp_eval.py --checkpoint checkpoints/epoch_1.pt --epochs 1

# every epoch, for a learning curve on BLiMP
python experiments/blimp_eval.py --checkpoint checkpoints/epoch_{1..10}.pt --epochs {1..10}

# quick smoke test (100 pairs per paradigm)
python experiments/blimp_eval.py --checkpoint checkpoints/epoch_1.pt --epochs 1 --limit-per-uid 100
```

`--epochs` tells the script how many epochs each checkpoint was trained for. It names the output
folders (`epoch_1`, `epoch_10`), draws the mean-vs-epoch plot, and, for 1 and 10, overlays the
assignment's reference numbers on the figure and prints the difference per term.

A full run scores about 134k sentences per checkpoint. On a 2-core cloud CPU that took about
5 minutes; a laptop GPU (`mps`) or CUDA GPU is much faster. The device is chosen automatically
(cuda, then mps, then cpu; `--device` to override).

### Output (`experiments/results/blimp/`)

| file | contents |
|---|---|
| `epoch_N/blimp_by_term.png` | accuracy per linguistic term, chance and mean lines, assignment reference ticks for epochs 1 and 10 |
| `epoch_N/summary.json` | accuracy per term, per field, per paradigm (all 67), overall numbers, settings used |
| `epoch_N/pairs.csv` | every pair: both sentences, their log probs and token counts, correct or not |
| `blimp_comparison_by_term.png` / `.csv` | when more than one checkpoint is given: one row per term, one dot per checkpoint (light = earliest, dark = latest), so the change per term is visible at a glance |
| `blimp_mean_vs_epoch.png` | mean accuracy against epochs, with the assignment's two reference points |

The console prints the same per-term table. To redraw figures without re-running the model:

```bash
python experiments/blimp_plots.py experiments/results/blimp/epoch_1/summary.json \
    experiments/results/blimp/epoch_10/summary.json --out-dir experiments/results/blimp
```

### Options worth knowing

| option | effect |
|---|---|
| `--append-eos` | also scores `<eos>` after each sentence. Training lines end in `<eos>`, so this treats each sentence as a complete utterance. Off by default (the usual BLiMP setup) |
| `--score mean` | compares mean log prob per token instead of the total (less biased towards shorter sentences) |
| `--save-token-logprobs` | writes each sentence's per-token log probs to `token_logprobs.jsonl`, useful for showing *where* the model prefers one sentence in the presentation |
| `--no-reference` | leaves the assignment's reference numbers off the figures |
| `--blimp-source {auto,cache,github,hf}` | where BLiMP comes from (default: cache, then GitHub, then Hugging Face) |

### Tests

```bash
python experiments/tests/test_blimp_eval.py     # or: python -m pytest experiments/tests
```

They use tiny random models (no checkpoint or download needed) and check that batched scores equal
separate forward passes, that dropout is off, the averaging, the too-long-sentence check, all
checkpoint formats, and the project tokenizer.

### Files

| file | role |
|---|---|
| `blimp_eval.py` | command-line entry point; scoring, aggregation, output |
| `blimp_data.py` | downloads, caches and loads BLiMP |
| `blimp_plots.py` | figures (also runnable on its own) and the assignment's reference numbers |
| `model_utils.py` | device choice, tokenizer wrapper, checkpoint save/load (usable by Experiment 1 too) |
| `tests/test_blimp_eval.py` | sanity checks |
