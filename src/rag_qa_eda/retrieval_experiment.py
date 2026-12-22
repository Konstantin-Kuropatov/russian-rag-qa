"""Train passage rerankers and evaluate them on project validation."""

import argparse
import json
import logging
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .paths import REPORTS
from .retrieval_data import (
    AUGMENT_SEED,
    AUGMENTATIONS,
    CANDIDATES,
    cached_candidates,
    input_hashes,
    load_data,
)
from .retrieval_features import FEATURES
from .retrieval_metrics import KEY_METRIC, clustered_delta_interval, hit, metrics

LOGGER = logging.getLogger(__name__)
SEEDS = (42, 123, 2026)
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
EPOCHS = 8
BATCH_SIZE = 256
LEARNING_RATE = 0.003
AUGMENT_PROBABILITY = 0.5


def train_subset(groups, fraction, seed):
    """Nested prefixes of shuffled groups, sized by the number of questions."""
    unique, group_idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(unique))
    prefix_sizes = np.cumsum(counts[order])
    cutoff = np.argmin(np.abs(prefix_sizes - fraction * len(groups))) + 1
    return np.flatnonzero(np.isin(group_idx, order[:cutoff]))


def architecture(model_type):
    n = len(FEATURES)
    if model_type == "linear":
        return nn.Linear(n, 1, bias=False)
    if model_type == "mlp":
        return nn.Sequential(
            nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
        )
    raise ValueError(f"Unknown model type: {model_type}")


def fit(model_type, original, altered, labels, indices, seed):
    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    augment_rng = np.random.default_rng(seed + 10000)
    training_features = original["features"][indices].reshape(-1, len(FEATURES))
    mean = torch.from_numpy(training_features.mean(axis=0, dtype=np.float64).astype(np.float32))
    scale = torch.from_numpy(training_features.std(axis=0, dtype=np.float64).astype(np.float32))
    scale.clamp_min_(1e-6)
    originals = torch.from_numpy(original["features"])
    alternative = torch.from_numpy(altered["features"]) if altered is not None else None
    gold_slots = target_slots(original, labels)
    alternative_slots = target_slots(altered, labels) if altered is not None else None
    model = architecture(model_type)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history = []
    for _ in range(EPOCHS):
        shuffled = order_rng.permutation(indices)
        total_loss, altered_count = 0.0, 0
        for start in range(0, len(shuffled), BATCH_SIZE):
            batch = shuffled[start : start + BATCH_SIZE]
            x, y = originals[batch], gold_slots[batch]
            if alternative is not None:
                chosen = (augment_rng.random(len(batch)) < AUGMENT_PROBABILITY) & altered[
                    "changed"
                ][batch]
                x[chosen] = alternative[batch[chosen]]
                y[chosen] = alternative_slots[batch[chosen]]
                altered_count += int(chosen.sum())
            optimizer.zero_grad(set_to_none=True)
            logits = model((x - mean) / scale).squeeze(-1)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
        history.append((total_loss / len(indices), altered_count))
    return model.eval(), mean, scale, history


def target_slots(prepared, labels):
    matching = prepared["candidates"] == labels[:, None]
    if not np.all(matching.sum(axis=1) == 1):
        raise ValueError("Each training ranking must contain its reference passage exactly once")
    return torch.from_numpy(matching.argmax(axis=1))


@torch.inference_mode()
def rank_candidates(model, mean, scale, candidates, features):
    features = torch.from_numpy(features)
    scores = torch.cat(
        [model((chunk - mean) / scale).squeeze(-1) for chunk in features.split(512)]
    ).numpy()
    # Equal scores preserve the existing order of the TF-IDF shortlist.
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(candidates, order, axis=1)


def predict(model, mean, scale, prepared, labels):
    ranked = rank_candidates(model, mean, scale, prepared["candidates"], prepared["features"])
    matching = ranked == labels[:, None]
    return np.where(matching.any(axis=1), matching.argmax(axis=1) + 1, 0), ranked


def run(output: Path, threads: int):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    hashes = input_hashes()
    corpus, qa = load_data()
    datasets, cache = cached_candidates(corpus, qa, hashes)
    train = qa.loc[qa.project_split.eq("train")].reset_index(drop=True)
    validation = qa.loc[qa.project_split.eq("validation")].reset_index(drop=True)
    clean_train = datasets["train_clean"]
    y_train, y_validation = train.gold.to_numpy(), validation.gold.to_numpy()
    evaluations = {
        "clean": datasets["validation_clean"],
        "stress": datasets["validation_both"],
    }
    experiments = [("linear", 1.0, "clean")]
    experiments += [("mlp", fraction, "clean") for fraction in FRACTIONS]
    experiments += [("mlp", 1.0, mode) for mode in AUGMENTATIONS if mode != "clean"]
    rows, losses, results = [], [], {}
    baseline = {name: key["ranks"] for name, key in evaluations.items()}
    for evaluation, ranks in baseline.items():
        rows.append(
            dict(
                model="tfidf",
                fraction=0,
                augmentation="clean",
                seed=None,
                train_questions=0,
                train_groups=0,
                evaluation=evaluation,
                **metrics(ranks),
            )
        )
    canonical_ids = corpus.canonical_id.to_numpy()
    pred = validation[
        [
            "row_key",
            "canonical_id",
            "question_type",
            "q_context_coverage",
            "context_reference_flag",
            "q_words",
        ]
    ].copy()
    pred["tfidf_rank"] = baseline["clean"]
    pred["tfidf_top1_id"] = canonical_ids[evaluations["clean"]["candidates"][:, 0]]
    for model_type, fraction, augmentation in experiments:
        for seed in SEEDS:
            train_idx = train_subset(train.split_group.to_numpy(), fraction, seed)
            LOGGER.info(
                "%s | %.0f%% | %s | seed %s | %s questions",
                model_type,
                100 * fraction,
                augmentation,
                seed,
                len(train_idx),
            )
            altered = None if augmentation == "clean" else datasets[f"train_{augmentation}"]
            model, mean, scale, history = fit(
                model_type, clean_train, altered, y_train, train_idx, seed
            )
            run_id = dict(model=model_type, fraction=fraction, augmentation=augmentation, seed=seed)
            for epoch, (loss, altered_count) in enumerate(history, 1):
                losses.append(
                    dict(**run_id, epoch=epoch, train_loss=loss, augmented_questions=altered_count)
                )
            for name, prepared in evaluations.items():
                ranks, ranked = predict(model, mean, scale, prepared, y_validation)
                rows.append(
                    dict(
                        **run_id,
                        train_questions=len(train_idx),
                        train_groups=train.split_group.iloc[train_idx].nunique(),
                        evaluation=name,
                        **metrics(ranks),
                    )
                )
                if fraction == 1:
                    results[(model_type, augmentation, name, seed)] = hit(ranks)
                if name == "clean" and augmentation == "clean" and fraction == 1:
                    pred[f"{model_type}_rank_{seed}"] = ranks
                    if seed == SEEDS[0]:
                        pred[f"{model_type}_top1_id"] = canonical_ids[ranked[:, 0]]
                LOGGER.info("  %s Recall@5 %.4f", name, hit(ranks).mean())
            if run_id == dict(model="mlp", fraction=1.0, augmentation="clean", seed=SEEDS[0]):
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "mean": mean,
                        "scale": scale,
                        "features": FEATURES,
                        "input_sha256": hashes,
                    },
                    cache / "mlp_seed42.pt",
                )

    comparisons = []
    for name in evaluations:
        predicted = {
            f"{model}/{aug}": np.stack([results[(model, aug, name, seed)] for seed in SEEDS]).mean(
                axis=0
            )
            for model, fraction, aug in experiments
            if fraction == 1
        }
        predicted["tfidf"] = hit(baseline[name]).astype(float)
        pairs = [("mlp/clean", "tfidf"), ("mlp/clean", "linear/clean")]
        pairs += [(f"mlp/{mode}", "mlp/clean") for mode in AUGMENTATIONS[1:]]
        for model, reference in pairs:
            delta = predicted[model] - predicted[reference]
            lo, hi = clustered_delta_interval(delta, validation.split_group.to_numpy())
            comparisons.append(
                dict(
                    evaluation=name,
                    model=model,
                    reference=reference,
                    delta=float(delta.mean()),
                    ci95_low=lo,
                    ci95_high=hi,
                )
            )
    count_rows = [
        {
            "variant": key,
            "questions": len(d["changed"]),
            "changed": int(d["changed"].sum()),
            "candidate_recall_at_50": float(hit(d["ranks"], CANDIDATES).mean()),
        }
        for key, d in datasets.items()
    ]
    metadata = {
        "key_metric_proposed": KEY_METRIC,
        "validation_questions": len(validation),
        "train_questions": len(train),
        "corpus_documents": len(corpus),
        "validation_groups": int(validation.split_group.nunique()),
        "candidate_count": CANDIDATES,
        "seed_values": SEEDS,
        "fractions": FRACTIONS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "augment_seed": AUGMENT_SEED,
        "augment_probability": AUGMENT_PROBABILITY,
        "torch_threads": threads,
        "model_parameters": {
            kind: sum(p.numel() for p in architecture(kind).parameters())
            for kind in ("linear", "mlp")
        },
        "features": FEATURES,
        "input_sha256": hashes,
        "versions": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("torch", "scikit-learn", "numpy", "pandas", "scipy")},
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "runs.csv", index=False)
    pd.DataFrame(losses).to_csv(output / "train_history.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_deltas.csv", index=False)
    pd.DataFrame(count_rows).to_csv(output / "candidate_coverage.csv", index=False)
    pred.to_csv(output / "validation_ranks.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
    LOGGER.info("Results written to %s", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORTS / "retrieval")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.output, args.threads)
    from .retrieval_report import build_figures

    build_figures(args.output)
