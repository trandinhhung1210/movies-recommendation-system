from math import isfinite
from numbers import Real

import numpy as np

from ..data import Dataset
from ..metrics.ranking import RankingMetric
from ..experiment.result import Result


class BaseMethod:
    def __init__(self, data=None, fmt="UIR", rating_threshold=4.0, seed=42, exclude_unknowns=True, verbose=False):
        if fmt != "UIR":
            raise ValueError("This baseline only supports UIR data")
        if not exclude_unknowns:
            raise ValueError("This baseline requires exclude_unknowns=True")
        if isinstance(rating_threshold, bool) or not isinstance(rating_threshold, Real) or not isfinite(rating_threshold):
            raise ValueError("Rating threshold must be a finite number")
        self.data = data
        self.seed = seed
        self.rating_threshold = float(rating_threshold)
        self.train_set = None
        self.test_set = None
        self.val_set = None
        self.diagnostics = {}

    @staticmethod
    def _validate_metrics(metrics):
        metrics = tuple(metrics)

        if not metrics:
            raise ValueError("At least one metric is required")

        visited = set()

        for metric in metrics:
            if not isinstance(metric, RankingMetric):
                raise TypeError("Each metric must be a RankingMetric")

            if metric.name in visited:
                raise ValueError("Metric names must be unique")

            visited.add(metric.name)

        return metrics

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

    def _evaluate(self, model, train_set, test_set, metrics) -> dict:
        if not getattr(model, "is_fitted", False):
            raise ValueError("Model must be fitted")

        # Train và test phải dùng chung bảng ánh xạ ID.
        if train_set.uid_map != test_set.uid_map or train_set.iid_map != test_set.iid_map:
            raise ValueError("Train and test must share mappings")
        if model.uid_map != train_set.uid_map or model.iid_map != train_set.iid_map:
            raise ValueError("Model and train must share mappings")
        if model.num_users != train_set.num_users or model.num_items != train_set.num_items:
            raise ValueError("Model and train dimensions must match")

        train = list(zip(*train_set.uir_tuple))
        test = list(zip(*test_set.uir_tuple))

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
                if item_id in known_items and rating >= self.rating_threshold:
                    relevant.add(item_id)

            if not relevant:
                diagnostics["skipped_no_positive_users"] += 1
                continue

            # Loại các item mà user đã tương tác trong train.
            candidates = []

            for item_id in catalog:
                if item_id not in seen[user_id]:
                    candidates.append(item_id)

            ranking, _ = model.rank(user_idx=user_id, item_indices=candidates, k=-1)
            ranking = tuple(ranking)

            if len(ranking) != len(candidates) or set(ranking) != set(candidates):
                raise ValueError("Model must return every candidate exactly once")

            scores = {}

            for metric in metrics:
                scores[metric.name] = metric.compute(gt_pos=relevant, pd_rank=ranking)

            per_user[user_id] = scores

        if not per_user:
            raise ValueError("No users have known positive test items to evaluate")

        diagnostics["evaluated_users"] = len(per_user)

        # Tính trung bình: mỗi user được đánh giá có trọng số bằng nhau.
        averages = {}

        for metric in metrics:
            total = 0.0

            for scores in per_user.values():
                total += scores[metric.name]

            averages[metric.name] = total / len(per_user)

        return {
            "averages": averages,
            "per_user": per_user,
            "diagnostics": diagnostics,
        }

    def build(self, train_data, test_data, val_data=None):
        """Tạo hai Dataset chung mapping; lọc unknown trong test như trước."""
        if val_data is not None:
            raise ValueError("This baseline only supports train and test")
        train = list(train_data)
        test = list(test_data)
        train_pairs = self._validate_records(train)
        test_pairs = self._validate_records(test)
        if not train or not test:
            raise ValueError("Train and test must not be empty")
        if train_pairs & test_pairs:
            raise ValueError("Train and test must not overlap")
        train_set = Dataset.from_uir(train, seed=self.seed)
        ratings = np.asarray(train_set.uir_tuple[2], dtype=float)
        train_set.min_rating = float(ratings.min())
        train_set.max_rating = float(ratings.max())
        train_set.global_mean = float(ratings.mean())
        users = []
        items = []
        ratings = []

        for user_id, item_id, rating in test:
            if user_id not in train_set.uid_map or item_id not in train_set.iid_map:
                continue
            users.append(train_set.uid_map[user_id])
            items.append(train_set.iid_map[item_id])
            ratings.append(rating)

        if not ratings:
            raise ValueError("No known test interactions remain")

        uir = (np.asarray(users, dtype=np.int32), np.asarray(items, dtype=np.int32), np.asarray(ratings, dtype=np.float32))
        test_set = Dataset(train_set.num_users, train_set.num_items, train_set.uid_map, train_set.iid_map, uir, seed=self.seed)
        self.train_set = train_set
        self.test_set = test_set
        return self

    def evaluate(self, model, metrics, user_based=False, show_validation=True):
        # Ranking luôn lấy trung bình theo user; baseline chưa có validation.
        metrics = self._validate_metrics(metrics)
        if self.train_set is None or self.test_set is None:
            raise ValueError("Build train and test datasets before evaluation")
        model.fit(self.train_set)
        model.transform(self.test_set)
        result = self._evaluate(model, self.train_set, self.test_set, metrics)
        self.diagnostics = result["diagnostics"]
        metric_user_results = {}
        for metric in metrics:
            metric_user_results[metric.name] = {}
            for user_id, scores in result["per_user"].items():
                metric_user_results[metric.name][user_id] = scores[metric.name]
        return Result(model.name, result["averages"], metric_user_results), None


def ranking_eval(model, metrics, train_set, test_set, val_set=None, rating_threshold=4.0, exclude_unknowns=True, verbose=False):
    """Đánh giá model đã fit; trả kết quả theo thứ tự metrics."""
    if val_set is not None:
        raise ValueError("This baseline only supports train and test")
    method = BaseMethod(rating_threshold=rating_threshold, exclude_unknowns=exclude_unknowns)
    metrics = tuple(metrics)
    if not metrics:
        return [], []
    metrics = method._validate_metrics(metrics)
    result = method._evaluate(model, train_set, test_set, metrics)
    avg_results = []
    user_results = []
    for metric in metrics:
        avg_results.append(result["averages"][metric.name])
        scores = {}
        for user_id, selected in result["per_user"].items():
            scores[user_id] = selected[metric.name]
        user_results.append(scores)
    return avg_results, user_results
