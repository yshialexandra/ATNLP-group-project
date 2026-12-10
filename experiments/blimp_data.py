"""Download and load the English BLiMP benchmark (Warstadt et al., 2020).

BLiMP has 67 paradigms (``UID``) of 1,000 minimal pairs each. Every pair carries a
``linguistics_term`` (13 values, e.g. ``anaphor_agreement``, ``island_effects``) and a ``field``
(morphology / syntax / semantics / syntax_semantics). Results are reported per linguistics term.

Sources, tried in this order by ``source="auto"``:
  1. a local cache of ``<UID>.jsonl`` files (``experiments/data/blimp`` by default)
  2. the original release on GitHub (alexwarstadt/blimp, ``data/<UID>.jsonl``)
  3. the Hugging Face copy (``nyu-mll/blimp``, one config per UID)
Whatever is downloaded is written to the cache, so later runs work offline.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from model_utils import EXPERIMENTS_DIR

DEFAULT_CACHE_DIR = EXPERIMENTS_DIR / "data" / "blimp"
GITHUB_URL = "https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/{uid}.jsonl"
HF_DATASET = "nyu-mll/blimp"

BLIMP_UIDS = [
    # anaphor_agreement
    "anaphor_gender_agreement", "anaphor_number_agreement",
    # argument_structure / s-selection
    "animate_subject_passive", "animate_subject_trans", "causative", "drop_argument", "inchoative",
    "intransitive", "passive_1", "passive_2", "transitive",
    # binding
    "principle_A_c_command", "principle_A_case_1", "principle_A_case_2", "principle_A_domain_1",
    "principle_A_domain_2", "principle_A_domain_3", "principle_A_reconstruction",
    # control_raising
    "existential_there_object_raising", "existential_there_subject_raising",
    "expletive_it_object_raising", "tough_vs_raising_1", "tough_vs_raising_2",
    # determiner_noun_agreement
    "determiner_noun_agreement_1", "determiner_noun_agreement_2",
    "determiner_noun_agreement_irregular_1", "determiner_noun_agreement_irregular_2",
    "determiner_noun_agreement_with_adj_2", "determiner_noun_agreement_with_adj_irregular_1",
    "determiner_noun_agreement_with_adj_irregular_2", "determiner_noun_agreement_with_adjective_1",
    # ellipsis
    "ellipsis_n_bar_1", "ellipsis_n_bar_2",
    # filler_gap_dependency
    "wh_questions_object_gap", "wh_questions_subject_gap", "wh_questions_subject_gap_long_distance",
    "wh_vs_that_no_gap", "wh_vs_that_no_gap_long_distance", "wh_vs_that_with_gap",
    "wh_vs_that_with_gap_long_distance",
    # irregular_forms
    "irregular_past_participle_adjectives", "irregular_past_participle_verbs",
    # island_effects
    "adjunct_island", "complex_NP_island", "coordinate_structure_constraint_complex_left_branch",
    "coordinate_structure_constraint_object_extraction", "left_branch_island_echo_question",
    "left_branch_island_simple_question", "sentential_subject_island", "wh_island",
    # npi_licensing
    "matrix_question_npi_licensor_present", "npi_present_1", "npi_present_2",
    "only_npi_licensor_present", "only_npi_scope", "sentential_negation_npi_licensor_present",
    "sentential_negation_npi_scope",
    # quantifiers
    "existential_there_quantifiers_1", "existential_there_quantifiers_2",
    "superlative_quantifiers_1", "superlative_quantifiers_2",
    # subject_verb_agreement
    "distractor_agreement_relational_noun", "distractor_agreement_relative_clause",
    "irregular_plural_subject_verb_agreement_1", "irregular_plural_subject_verb_agreement_2",
    "regular_plural_subject_verb_agreement_1", "regular_plural_subject_verb_agreement_2",
]
assert len(BLIMP_UIDS) == 67

_KEEP = ("sentence_good", "sentence_bad", "field", "linguistics_term", "UID", "pair_id")


def _normalise_row(row: dict, uid: str, index: int) -> dict:
    out = {k: row.get(k) for k in _KEEP}
    out["UID"] = out["UID"] or uid
    if out["field"]:
        out["field"] = out["field"].replace("/", "_")  # BLiMP mixes "syntax/semantics" and "syntax_semantics"
    pair_id = row.get("pair_id", row.get("pairID", index))
    out["pair_id"] = int(pair_id)
    return out


def _read_jsonl(path: Path, uid: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                rows.append(_normalise_row(json.loads(line), uid, i))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    tmp.replace(path)


def _download_github(uid: str) -> list[dict]:
    with urllib.request.urlopen(GITHUB_URL.format(uid=uid), timeout=60) as resp:
        text = resp.read().decode("utf-8")
    return [_normalise_row(json.loads(l), uid, i) for i, l in enumerate(text.splitlines()) if l.strip()]


def _download_hf(uid: str) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, uid, split="train")
    return [_normalise_row(row, uid, i) for i, row in enumerate(ds)]


def load_blimp(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    source: str = "auto",
    uids: list[str] | None = None,
    limit_per_uid: int | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Return BLiMP minimal pairs as a list of dicts.

    Each dict has ``sentence_good``, ``sentence_bad``, ``field``, ``linguistics_term``, ``UID`` and
    ``pair_id``. ``source`` is ``"auto"``, ``"cache"``, ``"github"`` or ``"hf"``.
    ``limit_per_uid`` keeps only the first N pairs of each paradigm (for quick smoke tests).
    """
    if source not in {"auto", "cache", "github", "hf"}:
        raise ValueError(f"unknown BLiMP source {source!r}")
    cache_dir = Path(cache_dir)
    uids = list(uids or BLIMP_UIDS)
    unknown = sorted(set(uids) - set(BLIMP_UIDS))
    if unknown:
        raise ValueError(f"unknown BLiMP paradigms: {unknown}")

    rows: list[dict] = []
    downloaded = 0
    for uid in uids:
        path = cache_dir / f"{uid}.jsonl"
        uid_rows = None
        if source in {"auto", "cache"} and path.exists():
            uid_rows = _read_jsonl(path, uid)
        if uid_rows is None:
            if source == "cache":
                raise FileNotFoundError(f"{path} is not cached; run once with --blimp-source auto")
            if verbose and downloaded == 0:
                print(f"downloading BLiMP into {cache_dir} ...", flush=True)
            fetchers = {"auto": [_download_github, _download_hf], "github": [_download_github],
                        "hf": [_download_hf]}[source]
            errors = []
            for fetch in fetchers:
                try:
                    uid_rows = fetch(uid)
                    break
                except Exception as exc:  # network / SSL / missing package
                    errors.append(f"{fetch.__name__}: {exc}")
            if uid_rows is None:
                raise RuntimeError(f"could not download BLiMP paradigm {uid!r}:\n  " + "\n  ".join(errors))
            _write_jsonl(path, uid_rows)
            downloaded += 1
        if limit_per_uid is not None:
            uid_rows = uid_rows[:limit_per_uid]
        rows.extend(uid_rows)
    if verbose and downloaded:
        print(f"saved {downloaded} paradigm file(s)")
    return rows
