"""Keep training positives out of the validation candidate generator."""

import numpy as np

from rag_qa_eda.retrieval_features import FEATURES, LexicalIndex


def test_reference_injection_is_training_only():
    documents = ["общий космос, первый", "общий космос, второй", "общий театр"]
    index = LexicalIndex(documents, candidate_count=2)
    queries = ["космос", "космос"]
    gold = np.asarray([2, 0])
    val_ids, features, ranks = index.candidates(queries, gold)
    train_ids, _, train_ranks = index.candidates(queries, gold, training=True)
    assert val_ids.tolist() == [[0, 1], [0, 1]]
    assert train_ids.tolist() == [[0, 2], [0, 1]]
    assert ranks.tolist() == train_ranks.tolist() == [3, 1]
    assert features.shape == (2, 2, len(FEATURES))
    assert np.isfinite(features).all()
