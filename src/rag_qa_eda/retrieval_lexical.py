"""Compare unsupervised text representations on the frozen retrieval validation split."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import Normalizer

from .paths import REPORTS
from .retrieval_data import load_data
from .retrieval_metrics import KEY_METRIC, clustered_delta_interval, hit, metrics

LOGGER = logging.getLogger(__name__)
TFIDF = "tfidf_words_1"
VARIANTS = (
    (TFIDF, "word", (1, 1), "tfidf"),
    ("bow_binary", "word", (1, 1), "binary"),
    ("bow_count", "word", (1, 1), "count"),
    ("word_bigrams_count", "word", (2, 2), "count"),
    ("word_unigrams_bigrams_count", "word", (1, 2), "count"),
    ("char_3_4_count", "char_wb", (3, 4), "count"),
)


def score_corpus(documents, questions, gold, *, analyzer, ngram_range, weighting):
    counter = CountVectorizer(
        analyzer=analyzer, ngram_range=ngram_range, binary=weighting == "binary", dtype=np.float32
    )
    counts = counter.fit_transform(documents)
    transform = TfidfTransformer() if weighting == "tfidf" else Normalizer()
    document_vectors = transform.fit_transform(counts).T.tocsr()
    ranks = np.empty(len(questions), dtype=np.int32)
    no_features = np.empty(len(questions), dtype=bool)
    doc_order = np.arange(len(documents))
    for start in range(0, len(questions), 96):
        end = min(start + 96, len(questions))
        query_vectors = transform.transform(counter.transform(questions[start:end])).tocsr()
        scores = (query_vectors @ document_vectors).toarray()
        target = gold[start:end]
        target_scores = scores[np.arange(len(target)), target][:, None]
        # Corpus order is canonical_id order. For equal scores use the smaller ID.
        ranks[start:end] = (
            1
            + (scores > target_scores).sum(axis=1)
            + ((scores == target_scores) & (doc_order < target[:, None])).sum(axis=1)
        )
        no_features[start:end] = np.diff(query_vectors.indptr) == 0
    return ranks, no_features, len(counter.vocabulary_)


def run(output: Path):
    corpus, qa = load_data()
    validation = qa.loc[qa.project_split.eq("validation")]
    documents, questions = corpus.context.tolist(), validation.question.tolist()
    gold, groups = validation.gold.to_numpy(), validation.split_group.to_numpy()
    predictions = validation[["row_key", "canonical_id"]].copy()
    rows = []
    for name, analyzer, ngram_range, weighting in VARIANTS:
        LOGGER.info("Scoring %s on %s validation questions", name, len(questions))
        ranks, no_features, vocab_size = score_corpus(
            documents,
            questions,
            gold,
            analyzer=analyzer,
            ngram_range=ngram_range,
            weighting=weighting,
        )
        predictions[name] = ranks
        tfidf_hits = hit(predictions[TFIDF].to_numpy())
        hits = hit(ranks)
        delta = hits.astype(float) - tfidf_hits
        lo, hi = clustered_delta_interval(delta, groups)
        rows.append(
            {
                "model": name,
                "analyzer": analyzer,
                "ngram_min": ngram_range[0],
                "ngram_max": ngram_range[1],
                "weighting": weighting,
                "vocabulary": vocab_size,
                "questions": len(questions),
                "no_vocabulary_features": int(no_features.sum()),
                "top5_hits": int(hits.sum()),
                "top5_hits_no_features": int(hits[no_features].sum()),
                **metrics(ranks),
                "delta_vs_tfidf": float(delta.mean()),
                "delta_ci95_low": lo,
                "delta_ci95_high": hi,
                "hits_gained_vs_tfidf": int((delta > 0).sum()),
                "hits_lost_vs_tfidf": int((delta < 0).sum()),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).sort_values(KEY_METRIC, ascending=False, kind="stable")
    summary.to_csv(output / "lexical_baselines.csv", index=False)
    predictions.to_csv(output / "lexical_ranks.csv", index=False)
    print(
        summary[["model", "recall_at_1", KEY_METRIC, "mrr_at_10", "recall_at_50"]].to_string(
            index=False
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORTS / "retrieval")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.output)
