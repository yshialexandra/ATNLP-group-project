"""Sanity checks for the BLiMP evaluation code. They use small random models, so no checkpoint
or download is needed. Run from the repository root with either

    python -m pytest experiments/tests
    python experiments/tests/test_blimp_eval.py
"""

import sys
import tempfile
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_utils import GPT2, BPETokenizer, load_model, save_checkpoint  # noqa: E402
from blimp_eval import score_sentences, summarise  # noqa: E402

BOS, EOS, PAD = 1, 2, 0


def tiny_model(seed=0, vocab=50, max_len=32):
    torch.manual_seed(seed)
    model = GPT2(vocab_size=vocab, emb_dim=32, num_layers=2, num_heads=4, dropout=0.1, max_len=max_len)
    return model.eval()


def random_sentences(n=20, vocab=50, seed=1):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        length = int(torch.randint(1, 15, (1,), generator=g))
        out.append(torch.randint(3, vocab, (length,), generator=g).tolist())
    return out


def manual_score(model, ids, append_eos=False):
    """One forward pass for one sentence, written out by hand."""
    seq = [BOS, *ids] + ([EOS] if append_eos else [])
    with torch.no_grad():
        logits = model(torch.tensor([seq[:-1]]))
    logprobs = torch.log_softmax(logits, dim=-1)[0]
    return sum(logprobs[i, seq[i + 1]].item() for i in range(len(seq) - 1)), len(seq) - 1


def test_matches_separate_forward_passes():
    model = tiny_model()
    sents = random_sentences()
    for append_eos in (False, True):
        sums, counts = score_sentences(model, sents, BOS, EOS if append_eos else None, PAD, batch_size=7)
        for s, total, n in zip(sents, sums, counts):
            ref_total, ref_n = manual_score(model, s, append_eos)
            assert n == ref_n
            assert abs(total - ref_total) < 1e-3, (total, ref_total)


def test_batch_size_and_neighbours_do_not_matter():
    model = tiny_model()
    sents = random_sentences(30)
    one_by_one, _ = score_sentences(model, sents, BOS, None, PAD, batch_size=1)
    batched, _ = score_sentences(model, sents, BOS, None, PAD, batch_size=64)
    assert torch.allclose(torch.tensor(one_by_one), torch.tensor(batched), atol=1e-4)


def test_dropout_is_off_and_scores_are_deterministic():
    model = tiny_model().train()  # score_sentences must switch to eval mode itself
    sents = random_sentences(10)
    a, _ = score_sentences(model, sents, BOS, None, PAD)
    b, _ = score_sentences(model, sents, BOS, None, PAD)
    assert (a == b).all()


def test_token_logprobs_add_up():
    model = tiny_model()
    sents = random_sentences(8)
    sums, counts, per_tok = score_sentences(model, sents, BOS, None, PAD, return_token_logprobs=True)
    for s, total, n, lp in zip(sents, sums, counts, per_tok):
        assert len(lp) == n == len(s)
        assert abs(lp.sum() - total) < 1e-4
        assert (lp <= 0).all()


def test_too_long_sentence_is_rejected():
    model = tiny_model(max_len=8)
    score_sentences(model, [[5] * 8], BOS, None, PAD)  # <bos> + 8 tokens -> 8 input positions: fits
    try:
        score_sentences(model, [[5] * 9], BOS, None, PAD)
    except ValueError:
        return
    raise AssertionError("expected a ValueError for a sentence longer than the context")


def test_summary_averages_paradigms_then_terms():
    rows = []
    # term A: paradigm a1 100% (2 pairs), a2 0% (2 pairs) -> 50%; term B: b1 75% (4 pairs)
    for uid, term, correct in [("a1", "A", [1, 1]), ("a2", "A", [0, 0]), ("b1", "B", [1, 1, 1, 0])]:
        for c in correct:
            rows.append({"UID": uid, "linguistics_term": term, "field": "syntax", "correct": bool(c), "tie": False})
    s = summarise(rows)
    assert s["per_term"]["A"]["accuracy_pct"] == 50.0
    assert s["per_term"]["B"]["accuracy_pct"] == 75.0
    assert s["overall"]["mean_over_terms_pct"] == 62.5
    assert abs(s["overall"]["pair_accuracy_pct"] - 62.5) < 1e-9


def test_checkpoint_formats_load_identically():
    model = tiny_model(seed=3)
    x = torch.randint(0, 50, (2, 10))
    with torch.no_grad():
        expected = model(x)
    config = {"vocab_size": 50, "emb_dim": 32, "num_layers": 2, "num_heads": 4, "max_len": 32}
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tmp = Path(tmp)
        save_checkpoint(tmp / "recommended.pt", model, config, epoch=1)
        torch.save(model.state_dict(), tmp / "bare.pt")
        torch.save({"model_state_dict": {f"_orig_mod.{k}": v for k, v in model.state_dict().items()},
                    "config": {"EMB_DIM": 32, "N_LAYERS": 2, "N_HEADS": 4}}, tmp / "compiled.pt")
        torch.save(model, tmp / "module.pt")
        for name in ("recommended.pt", "bare.pt", "compiled.pt", "module.pt"):
            overrides = {"num_heads": 4} if name == "bare.pt" else None
            loaded, info = load_model(tmp / name, overrides=overrides)
            with torch.no_grad():
                got = loaded(x)
            assert torch.allclose(got, expected, atol=1e-5), name
            assert loaded.output.weight is loaded.token_embeddings.weight, name
        assert load_model(tmp / "recommended.pt")[1]["epoch"] == 1


def test_project_tokenizer():
    path = Path(__file__).resolve().parents[2] / "tokenizer.json"
    if not path.exists():
        return
    tok = BPETokenizer(path)
    ids = tok.encode("Who should Derek hug after shocking Richard?")
    assert ids and tok.bos_id not in ids and tok.eos_id not in ids
    assert tok.decode(ids) == "Who should Derek hug after shocking Richard?"


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"all {len(tests)} tests passed")
