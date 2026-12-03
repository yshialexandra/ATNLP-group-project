"""Shared helpers for the experiments: device selection, tokenizer and checkpoint loading.

The model class lives in ``transformer.py`` at the repository root, so this module puts the
repository root on ``sys.path`` before importing it. Run the experiment scripts from anywhere;
paths are resolved relative to the repository.
"""

from __future__ import annotations

import random
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

EXPERIMENTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transformer import GPT2  # noqa: E402  (needs REPO_ROOT on sys.path)

DEFAULT_TOKENIZER_PATH = REPO_ROOT / "tokenizer.json"

# Special tokens used by buildTokenizer.py / dataLoaderLM.py (each training line is <bos> ... <eos>).
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

# ATNLP-GPT hyperparameters from the assignment description.
DEFAULT_MODEL_CONFIG = {
    "vocab_size": 8000,
    "emb_dim": 512,
    "num_layers": 4,
    "num_heads": 8,
    "max_len": 256,
    "dropout": 0.1,
}

# Different spellings a teammate's training script might use for the same setting.
_CONFIG_ALIASES = {
    "vocab_size": "vocab_size",
    "emb_dim": "emb_dim",
    "embedding_dim": "emb_dim",
    "d_model": "emb_dim",
    "n_embd": "emb_dim",
    "num_layers": "num_layers",
    "n_layers": "num_layers",
    "n_layer": "num_layers",
    "num_heads": "num_heads",
    "n_heads": "num_heads",
    "n_head": "num_heads",
    "max_len": "max_len",
    "max_sequence_length": "max_len",
    "max_seq_len": "max_len",
    "block_size": "max_len",
    "context_length": "max_len",
    "dropout": "dropout",
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str = "auto") -> torch.device:
    """Return the requested device, or the best available one for ``"auto"`` (cuda > mps > cpu)."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BPETokenizer:
    """Thin wrapper around the byte-level BPE ``tokenizer.json`` trained by ``2.trainTokenizer.py``.

    Uses the ``tokenizers`` library directly; ``encode`` gives the same ids as
    ``dataLoaderLM.load_tokenizer(...)(text, add_special_tokens=False)``, which is how the
    training data is encoded.
    """

    def __init__(self, path: str | Path = DEFAULT_TOKENIZER_PATH):
        from tokenizers import Tokenizer

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"tokenizer file not found: {self.path}")
        self._tok = Tokenizer.from_file(str(self.path))
        self.pad_id = self._require(PAD_TOKEN)
        self.bos_id = self._require(BOS_TOKEN)
        self.eos_id = self._require(EOS_TOKEN)

    def _require(self, token: str) -> int:
        idx = self._tok.token_to_id(token)
        if idx is None:
            raise ValueError(f"special token {token!r} is missing from {self.path}")
        return idx

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids)


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------

def save_checkpoint(path, model: GPT2, config: dict, optimizer=None, epoch=None, **extra) -> None:
    """Recommended checkpoint format (what ``load_model`` reads most reliably).

    ``config`` should hold the GPT2 constructor arguments, e.g. ``DEFAULT_MODEL_CONFIG``.
    """
    payload = {"model_state_dict": model.state_dict(), "config": dict(config)}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if epoch is not None:
        payload["epoch"] = epoch
    payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Checkpoints holding a pickled nn.Module or other Python objects need weights_only=False.
        # Only do this for checkpoints you trust (i.e. ones your own group trained).
        return torch.load(path, map_location="cpu", weights_only=False)


def _normalise_config(raw) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raw = vars(raw) if hasattr(raw, "__dict__") else {}
    out = {}
    for key, value in raw.items():
        canonical = _CONFIG_ALIASES.get(str(key).lower())
        if canonical is not None and value is not None:
            out[canonical] = value
    return out


def _clean_state_dict(state_dict: dict) -> dict:
    """Strip prefixes added by torch.compile (``_orig_mod.``) or DataParallel (``module.``)."""
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("_orig_mod.", "module."):
            while key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


def _infer_config_from_state_dict(state_dict: dict) -> dict:
    inferred = {}
    if "token_embeddings.weight" in state_dict:
        vocab_size, emb_dim = state_dict["token_embeddings.weight"].shape
        inferred.update(vocab_size=int(vocab_size), emb_dim=int(emb_dim))
    if "position_embeddings.weight" in state_dict:
        inferred["max_len"] = int(state_dict["position_embeddings.weight"].shape[0])
    layer_ids = {int(k.split(".")[1]) for k in state_dict if k.startswith("layers.")}
    if layer_ids:
        inferred["num_layers"] = max(layer_ids) + 1
    return inferred


def load_model(checkpoint_path, device="cpu", overrides: dict | None = None):
    """Load a GPT2 model from a checkpoint saved by the training script.

    Accepted formats:
      * ``torch.save(model, path)`` (whole module)
      * ``torch.save(model.state_dict(), path)`` (bare state dict)
      * ``torch.save({"model_state_dict"|"state_dict"|"model": ..., "config": {...}, "epoch": n}, path)``
      * ``.safetensors`` files

    Sizes (vocab, embedding dim, layers, context length) are read off the weights. The number
    of attention heads cannot be, so it comes from the checkpoint's config, ``overrides`` or the
    assignment default (8), in that order.

    Returns ``(model, info)`` where ``info`` has the resolved ``config``, the ``epoch`` if the
    checkpoint stored one, and the ``path``.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    overrides = _normalise_config(overrides or {})

    epoch = None
    ckpt_config: dict = {}
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        obj = load_file(str(path))
    else:
        obj = _torch_load(path)

    if isinstance(obj, torch.nn.Module):
        model = obj
        config = {
            "vocab_size": model.token_embeddings.num_embeddings,
            "emb_dim": model.token_embeddings.embedding_dim,
            "num_layers": len(model.layers),
            "num_heads": model.layers[0].mha.num_heads,
            "max_len": model.position_embeddings.num_embeddings,
        }
    else:
        if not isinstance(obj, dict):
            raise TypeError(f"don't know how to read a checkpoint of type {type(obj).__name__}")
        state_dict = None
        for key in ("model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], (dict, torch.nn.Module)):
                state_dict = obj[key]
                break
        if state_dict is None:
            state_dict = obj  # a bare state dict
        else:
            for key in ("config", "model_config", "hparams", "hyperparameters", "args"):
                if key in obj:
                    ckpt_config = _normalise_config(obj[key])
                    break
            epoch = obj.get("epoch")
        if isinstance(state_dict, torch.nn.Module):
            state_dict = state_dict.state_dict()
        state_dict = _clean_state_dict(state_dict)

        inferred = _infer_config_from_state_dict(state_dict)
        if "num_heads" not in ckpt_config and "num_heads" not in overrides:
            warnings.warn(
                f"{path.name}: number of attention heads not stored in the checkpoint; "
                f"assuming {DEFAULT_MODEL_CONFIG['num_heads']} (pass --num-heads if that is wrong).",
                stacklevel=2,
            )
        config = {**DEFAULT_MODEL_CONFIG, **ckpt_config, **inferred, **overrides}
        for key in ("vocab_size", "emb_dim", "num_layers", "max_len"):
            if key in inferred and key in overrides and int(overrides[key]) != inferred[key]:
                raise ValueError(
                    f"--{key.replace('_', '-')}={overrides[key]} does not match the checkpoint weights "
                    f"({inferred[key]})"
                )

        model = GPT2(
            vocab_size=int(config["vocab_size"]),
            emb_dim=int(config["emb_dim"]),
            num_layers=int(config["num_layers"]),
            num_heads=int(config["num_heads"]),
            dropout=float(config.get("dropout", 0.0)),
            max_len=int(config["max_len"]),
        )
        result = model.load_state_dict(state_dict, strict=False)
        # The output layer is tied to the token embeddings, so a checkpoint may omit it.
        missing = [k for k in result.missing_keys if k != "output.weight"]
        if missing or result.unexpected_keys:
            raise RuntimeError(
                f"{path.name} does not match transformer.GPT2.\n"
                f"  missing keys: {missing}\n  unexpected keys: {result.unexpected_keys}"
            )
        model.output.weight = model.token_embeddings.weight  # keep the tie after loading

    model.to(device)
    model.eval()
    return model, {"config": config, "epoch": epoch, "path": str(path)}
