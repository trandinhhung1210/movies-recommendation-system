from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from math import log2
from typing import Hashable

ItemId = Hashable


class RankingMetric(ABC):
    def __init__(self, k: int):
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f'k must be a positive integer, got {type(k)}')
        self._k = k

    @property
    def k(self) -> int:
        return self._k

    @property
    @abstractmethod
    def name(self) -> str:
        """A unique label, e.g. Recall@10."""
        return f"{self.__class__.__name__}@{self.k}"

    def _prepare(self, relevant: Iterable[ItemId], ranked_items: Sequence[ItemId]):
        """Return (relevant_set, ranking_tuple).

        Contract:
        - Both use the same item ID space (raw IDs or shared internal IDs).
        - Relevant IDs form a set; repeated relevant IDs count once.
        - Ranking must contain unique IDs, best first. Reject duplicates.
        - Reject empty relevant set; an empty ranking is allowed.
        - A ranking may be a prefix and need not contain every relevant item.
        - IDs must be hashable. Do not mutate the caller's containers.
        """
        relevant_set = set(relevant)
        if not relevant_set:
            raise ValueError('Relevant set must be non-empty')

        ranking_tuple = tuple(ranked_items)
        if len(ranking_tuple) != len(set(ranking_tuple)):
            raise ValueError('Ranking must contain unique items')
        return relevant_set, ranking_tuple

    @abstractmethod
    def compute(self, relevant: Iterable[ItemId], ranked_items: Sequence[ItemId]) -> float:
        """Compute this metric; concrete metrics provide their own formula."""
        raise NotImplementedError


class Recall(RankingMetric):
    @property
    def name(self) -> str:
        return f"Recall@{self.k}"

    def compute(self, relevant, ranked_items) -> float:
        relevant_set, ranking_tuple = self._prepare(relevant, ranked_items)
        top_k = ranking_tuple[:self.k]
        hits = 0
        for item in top_k:
            if item in relevant_set:
                hits += 1
        return hits / len(relevant_set)


class NDCG(RankingMetric):
    @property
    def name(self) -> str:
        return f"NDCG@{self.k}"

    def compute(self, relevant, ranked_items) -> float:
        relevant_set, ranking_tuple = self._prepare(relevant, ranked_items)
        top_k = ranking_tuple[:self.k]
        dcg = 0.0
        for rank, item in enumerate(top_k, start=1):
            if item in relevant_set:
                dcg += 1 / log2(rank + 1)

        ideal_hits = min(len(relevant_set), self.k)
        idcg = 0.0
        for rank in range(1, ideal_hits + 1):
            idcg += 1 / log2(rank + 1)

        return dcg / idcg
