"""Candidate selection and text-only features for passage ranking."""

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer

FEATURES = (
    "word_cosine",
    "char_cosine",
    "log_bm25",
    "word_coverage",
    "idf_coverage",
    "log_document_words",
    "log_query_words",
)
TOKEN = re.compile(r"(?u)\b\w\w+\b")
PROTECTED = {"нет", "никогда", "не", "ни", "без", "или", "ли", "до", "после", "кроме"}
FUNCTION_WORDS = {"это", "был", "была", "были", "является", "же", "бы", "этот", "эта", "эти"}


def perturb(text, mode, rng):
    """Make at most one deletion and one interior letter swap."""
    if mode in {"delete", "both"}:
        words = list(TOKEN.finditer(text))
        # Only remove filler words or copulas. Keep the first token and all entities/numbers.
        slots = (
            [m for m in words[1:] if m.group().islower() and m.group() in FUNCTION_WORDS]
            if len(words) >= 5
            else []
        )
        if slots:
            match = slots[rng.integers(len(slots))]
            text = text[: match.start()] + text[match.end() :].lstrip(" ")
    if mode in {"typo", "both"}:
        swaps = []
        for m in list(TOKEN.finditer(text))[1:]:
            word = m.group()
            if not re.fullmatch(r"[а-яё]{5,}", word) or word in PROTECTED | FUNCTION_WORDS:
                continue
            swaps.extend(
                m.start() + pos for pos in range(1, len(word) - 2) if word[pos] != word[pos + 1]
            )
        if swaps:
            pos = swaps[rng.integers(len(swaps))]
            text = text[:pos] + text[pos + 1] + text[pos] + text[pos + 2 :]
    return text


class LexicalIndex:
    """All statistics are fitted on the fixed corpus of texts."""

    def __init__(self, documents, candidate_count):
        self.candidate_count = candidate_count
        self.counter = CountVectorizer(dtype=np.float32)
        counts = self.counter.fit_transform(documents).tocsr()
        self.tfidf = TfidfTransformer()
        self.word_documents = self.tfidf.fit_transform(counts).T.tocsr()
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 4), min_df=3, dtype=np.float32
        )
        self.char_documents = self.char.fit_transform(documents).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        self.log_lengths = np.log1p(lengths)
        binary = counts.copy()
        binary.data.fill(1)
        self.presence = binary.T.tocsr()
        self.idf = self.tfidf.idf_
        df = np.asarray(binary.sum(axis=0)).ravel()
        bm25_idf = np.log1p((len(documents) - df + 0.5) / (df + 0.5))
        norm = (1.2 * (0.25 + 0.75 * lengths / lengths.mean())).repeat(np.diff(counts.indptr))
        counts.data = bm25_idf[counts.indices] * (2.2 * counts.data) / (counts.data + norm)
        self.bm25 = counts.T.tocsr()

    def candidates(self, texts, gold, *, training=False, batch_size=96):
        """Generate exact TF-IDF candidates; allow gold injection only at training time."""
        n = len(texts)
        k = self.candidate_count
        doc_ids = np.empty((n, k), dtype=np.int32)
        feats = np.empty((n, k, len(FEATURES)), dtype=np.float32)
        ranks = np.empty(n, dtype=np.int32)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch = texts[start:end]
            rows = np.arange(end - start)
            expected = gold[start:end]
            counts = self.counter.transform(batch)
            word_scores = (self.tfidf.transform(counts) @ self.word_documents).toarray()
            gold_scores = word_scores[rows, expected][:, None]
            ranks[start:end] = (
                1
                + (word_scores > gold_scores).sum(axis=1)
                + (
                    (word_scores == gold_scores)
                    & (np.arange(word_scores.shape[1]) < expected[:, None])
                ).sum(axis=1)
            )
            # The corpus is sorted by canonical_id, which resolves ties deterministically.
            candidates = np.argsort(-word_scores, axis=1, kind="stable")[:, :k].copy()
            if training:
                missing = ranks[start:end] > k
                candidates[missing, -1] = expected[missing]
            doc_ids[start:end] = candidates

            char_queries = self.char.transform(batch).tocsr()
            char_scores = np.asarray(
                self.char_documents[candidates.ravel()]
                .multiply(char_queries[rows.repeat(k)])
                .sum(axis=1)
            ).reshape(candidates.shape)
            unique = counts.copy()
            unique.data.fill(1)
            bm25_scores = self._gather(unique @ self.bm25, candidates)
            overlap = self._gather(unique @ self.presence, candidates)
            idf_queries = unique.multiply(self.idf).tocsr()
            weighted = self._gather(idf_queries @ self.presence, candidates)
            idf_totals = np.asarray(idf_queries.sum(axis=1)).ravel()
            q_lengths = np.array([len(TOKEN.findall(t)) for t in batch], dtype=np.float32)
            feats[start:end] = np.stack(
                [
                    word_scores[rows[:, None], candidates],
                    char_scores,
                    np.log1p(bm25_scores),
                    overlap / np.maximum(np.diff(unique.indptr), 1)[:, None],
                    weighted / np.maximum(idf_totals, 1)[:, None],
                    self.log_lengths[candidates],
                    np.broadcast_to(np.log1p(q_lengths)[:, None], candidates.shape),
                ],
                axis=-1,
            )
        return doc_ids, feats, ranks

    @staticmethod
    def _gather(matrix, candidates):
        rows = np.arange(len(candidates))[:, None]
        selected = sparse.csr_matrix(matrix)[rows, candidates]
        return selected.toarray() if sparse.issparse(selected) else np.asarray(selected)
