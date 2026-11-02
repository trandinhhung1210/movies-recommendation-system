from collections.abc import Sequence
from math import isfinite
from numbers import Real

from starter.metrics.ranking import RankingMetric


class RankingEvaluator:
    def __init__(self, metrics: Sequence[RankingMetric], rating_threshold: float = 4.0):
        self._metrics = tuple(metrics)

        if not self._metrics:
            raise ValueError("At least one metric is required")

        visited = set()

        for metric in self._metrics:
            if not isinstance(metric, RankingMetric):
                raise TypeError("Each metric must be a RankingMetric")

            if metric.name in visited:
                raise ValueError("Metric names must be unique")

            visited.add(metric.name)

        if isinstance(rating_threshold, bool) or not isinstance(rating_threshold, Real) or not isfinite(rating_threshold):
            raise ValueError("Rating threshold must be a finite number")

        self._rating_threshold = float(rating_threshold)

    def _validate_records(self, records):
        visited = set()

        for row in records:
            if not isinstance(row, (tuple, list)) or len(row) != 3:
                raise ValueError("Each interaction must contain (user_id, item_id, rating)")

            user_id, item_id, rating = row
            pair = (user_id, item_id)

            try:
                hash(pair)
            except TypeError:
                raise ValueError("User and item IDs must be hashable") from None

            if isinstance(rating, bool) or not isinstance(rating, Real) or not isfinite(rating):
                raise ValueError("Rating must be a finite number")

            if pair in visited:
                raise ValueError("Duplicate user-item pair")

            visited.add(pair)

        return visited

    def _validate(self, model, train, test):
        if not getattr(model, "is_fitted", False):
            raise ValueError("Model must be fitted")

        if not train or not test:
            raise ValueError("Train and test must not be empty")

        train_pairs = self._validate_records(train)
        test_pairs = self._validate_records(test)

        if train_pairs & test_pairs:
            raise ValueError("Train and test must not overlap")

    def evaluate(self, model, train_records, test_records) -> dict:
        train = list(train_records)
        test = list(test_records)

        self._validate(model, train, test)

        # Thu thập các item trong train và lịch sử tương tác của từng user.
        catalog = []
        known_items = set()
        seen = {}

        for user_id, item_id, rating in train:
            if item_id not in known_items:
                known_items.add(item_id)
                catalog.append(item_id)

            if user_id not in seen:
                seen[user_id] = set()

            seen[user_id].add(item_id)

        # Gom các tương tác test theo từng user.
        group = {}
        unknown_items = 0

        for user_id, item_id, rating in test:
            if user_id not in group:
                group[user_id] = []

            group[user_id].append((user_id, item_id, rating))

            if item_id not in known_items:
                unknown_items += 1

        per_user = {}

        diagnostics = {
            "test_users": len(group),
            "evaluated_users": 0,
            "skipped_unknown_users": 0,
            "skipped_no_positive_users": 0,
            "unknown_item_interactions": unknown_items,
        }

        for user_id, selected in group.items():
            if user_id not in seen:
                diagnostics["skipped_unknown_users"] += 1
                continue

            # Item liên quan phải xuất hiện trong train và có rating đạt ngưỡng.
            relevant = set()

            for _, item_id, rating in selected:
                if item_id in known_items and rating >= self._rating_threshold:
                    relevant.add(item_id)

            if not relevant:
                diagnostics["skipped_no_positive_users"] += 1
                continue

            # Loại các item mà user đã tương tác trong train.
            candidates = []

            for item_id in catalog:
                if item_id not in seen[user_id]:
                    candidates.append(item_id)

            ranking = tuple(model.rank(user_id, candidates))

            if len(ranking) != len(candidates) or set(ranking) != set(candidates):
                raise ValueError("Model must return every candidate exactly once")

            scores = {}

            for metric in self._metrics:
                scores[metric.name] = metric.compute(relevant, ranking)

            per_user[user_id] = scores

        if not per_user:
            raise ValueError("No users have known positive test items to evaluate")

        diagnostics["evaluated_users"] = len(per_user)

        # Tính trung bình: mỗi user được đánh giá có trọng số bằng nhau.
        averages = {}

        for metric in self._metrics:
            total = 0.0

            for scores in per_user.values():
                total += scores[metric.name]

            averages[metric.name] = total / len(per_user)

        return {
            "averages": averages,
            "per_user": per_user,
            "diagnostics": diagnostics,
        }