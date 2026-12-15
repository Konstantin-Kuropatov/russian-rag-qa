"""Summaries and figures for the retrieval experiment."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

METRICS = ["recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10", "recall_at_50"]
LABELS = {
    "clean": "Без аугментации",
    "delete": "Удаление слова",
    "typo": "Опечатка",
    "both": "Оба способа",
}


def aggregate(runs):
    keys = ["model", "fraction", "augmentation", "evaluation"]
    grouped = runs.groupby(keys, sort=False)
    stats = grouped[METRICS].agg(["mean", "std"])
    stats.columns = ["_".join(col) for col in stats.columns]
    stats["train_size_min"] = grouped.train_questions.min()
    stats["train_size_max"] = grouped.train_questions.max()
    stats["runs"] = grouped.size()
    return stats.reset_index()


def count_errors(ranks, output):
    ranks = ranks.assign(
        tfidf_hit=ranks.tfidf_rank.le(5),
        missing_candidate=ranks.mlp_rank_42.eq(0),
        mlp_hit=ranks.mlp_rank_42.between(1, 5),
        rank_failure=ranks.mlp_rank_42.gt(5),
        overlap=pd.cut(
            ranks.q_context_coverage,
            [-0.001, 0.25, 0.5, 0.75, 1.0],
            labels=["0–25%", ">25–50%", ">50–75%", ">75–100%"],
        ),
    )
    ranks["rescued_by_mlp"] = ~ranks.tfidf_hit & ranks.mlp_hit
    ranks["lost_by_mlp"] = ranks.tfidf_hit & ~ranks.mlp_hit
    totals = ranks.groupby(["tfidf_hit", "mlp_hit"], sort=False).size().rename("n").reset_index()
    totals.to_csv(output / "hit_transitions.csv", index=False)
    tables = []
    for key in ("overlap", "question_type", "context_reference_flag"):
        group = ranks.groupby(key, observed=True, dropna=False)
        part = group.agg(
            questions=("row_key", "size"),
            candidate_misses=("missing_candidate", "sum"),
            ranking_misses=("rank_failure", "sum"),
            tfidf_hits=("tfidf_hit", "sum"),
            mlp_hits=("mlp_hit", "sum"),
            rescued_by_mlp=("rescued_by_mlp", "sum"),
            lost_by_mlp=("lost_by_mlp", "sum"),
        ).reset_index(names="slice")
        part.insert(0, "category", key)
        tables.append(part)
    slices = pd.concat(tables, ignore_index=True)
    slices.to_csv(output / "error_slices_seed42.csv", index=False)
    return slices


def build_figures(output: Path):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    stats = aggregate(pd.read_csv(output / "runs.csv"))
    stats.to_csv(output / "aggregates.csv", index=False)
    clean = stats.loc[stats.evaluation.eq("clean")]
    tfidf = clean.loc[clean.model.eq("tfidf")].iloc[0]
    mlp = clean.loc[clean.model.eq("mlp") & clean.augmentation.eq("clean")].sort_values("fraction")
    blue, orange, gray = "#225ea8", "#c45c26", "#556270"

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.errorbar(
        mlp.fraction * 100,
        mlp.recall_at_5_mean,
        yerr=mlp.recall_at_5_std,
        color=blue,
        marker="o",
        capsize=4,
        label="MLP · среднее ± SD",
    )
    ax.axhline(tfidf.recall_at_5_mean, color=gray, linestyle="--", label="TF-IDF")
    ax.axhline(tfidf.recall_at_50_mean, color=orange, linestyle=":", label="Предел TF-IDF top-50")
    for row in mlp.itertuples():
        ax.annotate(
            f"{row.recall_at_5_mean:.2%}",
            (100 * row.fraction, row.recall_at_5_mean),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
        )
    ax.set(
        xlabel="Доля обучающих вопросов, %",
        ylabel="Recall@5",
        xticks=[10, 25, 50, 100],
        title="Как меняется качество с объёмом обучения",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="center right")
    fig.savefig(output / "learning_curve.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (name, title) in zip(
        axes, [("clean", "Исходные вопросы"), ("stress", "Синтетические искажения")], strict=True
    ):
        part = stats.loc[stats.model.eq("mlp") & stats.fraction.eq(1) & stats.evaluation.eq(name)]
        part = part.set_index("augmentation").loc[list(LABELS)]
        base = part.loc["clean", "recall_at_5_mean"]
        values = (part.recall_at_5_mean.to_numpy() - base) * 100
        deviations = part.recall_at_5_std.to_numpy() * 100
        ax.errorbar(
            values,
            np.arange(len(values)),
            xerr=deviations,
            marker="o",
            color=blue,
            linestyle="none",
            capsize=4,
        )
        ax.set(
            title=f"{title}\nБез аугментации {base:.2%}",
            xlabel="Изменение Recall@5, п. п.",
            yticks=np.arange(len(values)),
            yticklabels=LABELS.values(),
        )
        ax.margins(x=0.14)
        ax.axvline(0, color=gray, linestyle="--", linewidth=1)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.savefig(output / "augmentations.png", dpi=160)
    plt.close(fig)

    slices = count_errors(pd.read_csv(output / "validation_ranks.csv"), output)
    overlap = slices.loc[slices.category.eq("overlap")]
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    candidate = overlap.candidate_misses / overlap.questions
    rerank = overlap.ranking_misses / overlap.questions
    labels = [f"{row.slice}  (n={row.questions})" for row in overlap.itertuples()]
    ax.barh(labels, candidate, color=orange, label="Эталона нет среди 50 кандидатов")
    ax.barh(labels, rerank, left=candidate, color=blue, label="Эталон на местах 6–50 после MLP")
    ax.set(
        xlabel="Доля от вопросов в группе",
        ylabel="Покрытие слов вопроса",
        title="Где теряется нужный абзац · MLP, seed 42",
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, min(1.0, max(0.1, 1.13 * (candidate + rerank).max())))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    fig.legend(loc="outside lower center", ncols=1)
    fig.savefig(output / "error_breakdown.png", dpi=160)
    plt.close(fig)
