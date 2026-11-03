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
        """Tên riêng của metric, ví dụ Recall@10."""
        return f"{self.__class__.__name__}@{self.k}"

    def _prepare(self, relevant: Iterable[ItemId], ranked_items: Sequence[ItemId]):
        """Chuẩn hóa dữ liệu; không chấp nhận relevant rỗng hoặc ranking trùng item."""
        relevant_set = set(relevant)
        if not relevant_set:
            raise ValueError('Relevant set must be non-empty')

        ranking_tuple = tuple(ranked_items)
        if len(ranking_tuple) != len(set(ranking_tuple)):
            raise ValueError('Ranking must contain unique items')
        return relevant_set, ranking_tuple

    @abstractmethod
    def compute(self, gt_pos: Iterable[ItemId], pd_rank: Sequence[ItemId], **kwargs) -> float:
        """Tính điểm theo công thức của từng metric."""
        raise NotImplementedError


class Recall(RankingMetric):
    @property
    def name(self) -> str:
        return f"Recall@{self.k}"

    def compute(self, gt_pos, pd_rank, **kwargs) -> float:
        relevant_set, ranking_tuple = self._prepare(gt_pos, pd_rank)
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

    def compute(self, gt_pos, pd_rank, **kwargs) -> float:
        relevant_set, ranking_tuple = self._prepare(gt_pos, pd_rank)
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
