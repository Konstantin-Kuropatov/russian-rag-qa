"""Metrics for retrieval with one labelled document per query."""

import numpy as np

KEY_METRIC = "recall_at_5"


def hit(ranks, k=5):
    return (ranks > 0) & (ranks <= k)


def metrics(ranks):
    return {
        "recall_at_1": float(hit(ranks, 1).mean()),
        KEY_METRIC: float(hit(ranks).mean()),
        "recall_at_10": float(hit(ranks, 10).mean()),
        "mrr_at_10": float(np.where(hit(ranks, 10), 1.0 / np.maximum(ranks, 1), 0.0).mean()),
        "recall_at_50": float(hit(ranks, 50).mean()),
    }


def clustered_delta_interval(delta, groups, seed=917):
    """Paired percentile bootstrap over validation groups, holding fitted runs fixed."""
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    sums = np.bincount(idx, weights=delta)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(counts), size=(2000, len(counts)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(values, [0.025, 0.975]).tolist()
