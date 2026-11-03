"""Benchmark MF tự triển khai và MF của Cornac trên cùng các thí nghiệm."""

from statistics import mean, stdev
from time import perf_counter

import numpy as np
from cornac.data import Dataset as CornacDataset
from cornac.models import MF as CornacMF

from implement.datasets import movielens
from implement.eval_methods import StratifiedSplit, ranking_eval
from implement.metrics import NDCG, Recall
from implement.models import MF


SEEDS = (1, 42, 3005)
CONFIGS = (
    {"k": 10, "max_iter": 20},
    {"k": 20, "max_iter": 20},
    {"k": 50, "max_iter": 20},
)
LEARNING_RATE = 0.01
LAMBDA_REG = 0.02
METRICS = (Recall(10), NDCG(10))
DETAIL_HEADER = (
    f"{'model':<10} {'k':>3} {'seed':>6} {'Recall@10':>10} "
    f"{'NDCG@10':>10} {'train(s)':>10} {'rank(s)':>10}"
)
SUMMARY_HEADER = (
    f"{'model':<10} {'k':>3} {'Recall@10':>18} "
    f"{'NDCG@10':>18} {'train(s)':>18} {'rank(s)':>18}"
)


class CornacModel:
    """Adapter tối thiểu để Cornac dùng được với bộ đánh giá nội bộ."""

    def __init__(self, seed, **params):
        self.name = "Cornac MF"
        self.model = CornacMF(
            name=self.name,
            learning_rate=LEARNING_RATE,
            lambda_reg=LAMBDA_REG,
            seed=seed,
            **params,
        )
        self.is_fitted = False

    def fit(self, train_set):
        self.model.fit(CornacDataset.from_uir(zip(*train_set.uir_tuple), seed=self.model.seed))
        self.num_users, self.num_items = train_set.num_users, train_set.num_items
        self.uid_map, self.iid_map = train_set.uid_map, train_set.iid_map
        self.is_fitted = True
        return self

    def transform(self, test_set):
        return self

    def rank(self, user_idx, item_indices=None, k=-1):
        item_indices = np.arange(self.num_items) if item_indices is None else np.asarray(item_indices)
        scores = np.asarray(self.model.score(user_idx))[item_indices]
        order = np.argsort(scores)[::-1]
        if k != -1:
            order = order[:k]
        return item_indices[order], scores[order]


def evaluate(model, split):
    start = perf_counter()
    model.fit(split.train_set)
    train_seconds = perf_counter() - start

    model.transform(split.test_set)
    start = perf_counter()
    scores, _ = ranking_eval(
        model,
        METRICS,
        split.train_set,
        split.test_set,
    )
    rank_seconds = perf_counter() - start
    return scores, train_seconds, rank_seconds


def run(data):
    results = []

    for config in CONFIGS:
        for seed in SEEDS:
            split = StratifiedSplit(data=data, seed=seed, fmt="UIR")
            models = (
                ("Self MF", MF(
                    learning_rate=LEARNING_RATE,
                    lambda_reg=LAMBDA_REG,
                    seed=seed,
                    **config,
                )),
                ("Cornac MF", CornacModel(seed=seed, **config)),
            )

            for name, model in models:
                scores, train_seconds, rank_seconds = evaluate(model, split)
                results.append({
                    "model": name,
                    "k": config["k"],
                    "seed": seed,
                    "recall": scores[0],
                    "ndcg": scores[1],
                    "train_seconds": train_seconds,
                    "rank_seconds": rank_seconds,
                })

    print("DETAILS")
    print(DETAIL_HEADER)
    for row in results:
        print(
            f"{row['model']:<10} {row['k']:>3} {row['seed']:>6} "
            f"{row['recall']:>10.4f} {row['ndcg']:>10.4f} "
            f"{row['train_seconds']:>10.3f} {row['rank_seconds']:>10.3f}"
        )

    print("\nSUMMARY (mean +/- std)")
    print(SUMMARY_HEADER)
    for model in ("Self MF", "Cornac MF"):
        for k in (config["k"] for config in CONFIGS):
            rows = [row for row in results if row["model"] == model and row["k"] == k]
            summary = (
                f"{mean(row['recall'] for row in rows):.4f} +/- "
                f"{stdev(row['recall'] for row in rows):.4f}",
                f"{mean(row['ndcg'] for row in rows):.4f} +/- "
                f"{stdev(row['ndcg'] for row in rows):.4f}",
                f"{mean(row['train_seconds'] for row in rows):.3f} +/- "
                f"{stdev(row['train_seconds'] for row in rows):.3f}",
                f"{mean(row['rank_seconds'] for row in rows):.3f} +/- "
                f"{stdev(row['rank_seconds'] for row in rows):.3f}",
            )
            print(
                f"{model:<10} {k:>3} {summary[0]:>18} {summary[1]:>18} "
                f"{summary[2]:>18} {summary[3]:>18}"
            )


if __name__ == "__main__":
    run(movielens.load_feedback())
