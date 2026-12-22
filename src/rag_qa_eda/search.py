"""Поиск на модели третьего чекпойнта."""

import torch

from .data import canonicalize, load_corpus
from .paths import ROOT
from .retrieval_data import CANDIDATES
from .retrieval_experiment import architecture, rank_candidates
from .retrieval_features import FEATURES, LexicalIndex
from .schemas import Passage


class Retriever:
    def __init__(self) -> None:
        corpus = (
            canonicalize(load_corpus()).drop_duplicates("canonical_id").sort_values("canonical_id")
        )
        self.passages = [
            Passage(canonical_id=row.canonical_id, text=row.context) for row in corpus.itertuples()
        ]
        self.index = LexicalIndex(corpus.context.tolist(), CANDIDATES)
        weights = torch.load(ROOT / "models/mlp_seed42.pt", map_location="cpu", weights_only=True)
        if weights["features"] != FEATURES:
            raise ValueError("Порядок признаков не совпадает с обучением MLP")
        self.model = architecture("mlp")
        self.model.load_state_dict(weights["state_dict"])
        self.model.eval()
        self.mean, self.scale = weights["mean"], weights["scale"]

    def search(self, question: str, top_k: int) -> list[Passage]:
        candidates, features, _ = self.index.candidates([question])
        if features[0, 0, FEATURES.index("word_cosine")] == 0:
            return []
        ranked = rank_candidates(self.model, self.mean, self.scale, candidates, features)
        return [self.passages[i] for i in ranked[0, :top_k]]
