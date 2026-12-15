"""Prepare train and validation rankings using the frozen EDA split."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import retrieval_features
from .paths import PROCESSED, ROOT
from .retrieval_features import LexicalIndex, perturb

LOGGER = logging.getLogger(__name__)
CANDIDATES = 50
AUGMENT_SEED = 5601
AUGMENTATIONS = ("clean", "delete", "typo", "both")
INPUTS = ("corpus_canonical.parquet", "qa_features.parquet", "qrels_canonical.parquet")


def load_data(input_dir=PROCESSED):
    """Read only train and validation questions and verify canonical relevance."""
    filters = [("project_split", "in", ["train", "validation"])]
    columns = [
        "row_key",
        "question",
        "project_split",
        "split_group",
        "question_type",
        "q_context_coverage",
        "context_reference_flag",
        "q_words",
        "answer_text",
    ]
    corpus = pd.read_parquet(input_dir / INPUTS[0], columns=["canonical_id", "context"])
    corpus = corpus.sort_values("canonical_id").reset_index(drop=True)
    qa = pd.read_parquet(input_dir / INPUTS[1], columns=columns, filters=filters)
    qrels = pd.read_parquet(input_dir / INPUTS[2], filters=filters)
    if not qrels.label_available.all() or not qrels.score.eq(1).all():
        raise ValueError("The experiment expects one positive canonical qrel per labelled question")
    qa_count = len(qa)
    qa = qa.merge(
        qrels[["row_key", "project_split", "canonical_id"]],
        how="inner",
        on=["row_key", "project_split"],
        validate="one_to_one",
    ).sort_values("row_key")
    if len(qa) != qa_count or len(qa) != len(qrels) or qa.split_group.isna().any():
        raise ValueError("Prepared QA and qrels disagree")
    qa["gold"] = pd.Index(corpus.canonical_id).get_indexer(qa.canonical_id)
    if qa.gold.lt(0).any() or qa.groupby("split_group").project_split.nunique().max() != 1:
        raise ValueError("Missing corpus IDs or overlapping train and validation groups")
    return corpus, qa.reset_index(drop=True)


def input_hashes(input_dir=PROCESSED):
    try:
        return {
            name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest() for name in INPUTS
        }
    except FileNotFoundError as error:
        raise FileNotFoundError("Prepare the EDA data first: uv run rag-eda all") from error


def cached_candidates(corpus, qa, hashes, cache_root=ROOT / ".cache" / "retrieval"):
    signature = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()
        + Path(__file__).read_bytes()
        + Path(retrieval_features.__file__).read_bytes()
        + (ROOT / "uv.lock").read_bytes()
    ).hexdigest()[:16]
    cache = cache_root / signature
    cache.mkdir(parents=True, exist_ok=True)
    train = qa.loc[qa.project_split.eq("train")]
    validation = qa.loc[qa.project_split.eq("validation")]
    variants = [(train, "train", mode) for mode in AUGMENTATIONS]
    variants += [(validation, "validation", mode) for mode in ("clean", "both")]
    index = None
    datasets = {}
    for rows, split, mode in variants:
        name = f"{split}_{mode}"
        path = cache / f"{name}.npz"
        if not path.exists():
            if index is None:
                LOGGER.info("Indexing %s canonical passages", len(corpus))
                index = LexicalIndex(corpus.context.tolist(), CANDIDATES)
            original = rows.question.tolist()
            rng = np.random.default_rng(AUGMENT_SEED)
            texts = original if mode == "clean" else [perturb(q, mode, rng) for q in original]
            changed = np.asarray([a != b for a, b in zip(original, texts, strict=True)])
            LOGGER.info("Scoring %s (%s/%s altered questions)", name, changed.sum(), len(original))
            candidates, features, ranks = index.candidates(
                texts, rows.gold.to_numpy(), training=split == "train"
            )
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, candidates=candidates, features=features, ranks=ranks, changed=changed)
            temp.replace(path)
        with np.load(path) as data:
            datasets[name] = dict(data)
    return datasets, cache
