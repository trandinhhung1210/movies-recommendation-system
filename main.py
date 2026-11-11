"""Hệ thống gợi ý items theo user."""

import sys
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from implement.models import MF
from implement.eval_methods import StratifiedSplit
from implement.metrics import Recall, NDCG
from implement.datasets import movielens
from implement.serving.app import App


SEED = 3005

DATA = movielens.load_feedback()
ITEM_METADATA = movielens.load_movies()

model = MF(seed=SEED)

eval_method = StratifiedSplit(data=DATA, seed=SEED, fmt="UIR")

metrics = [
    Recall(10),
    NDCG(10)
]

App(
    data=DATA,
    model=model,
    metrics=metrics,
    eval_method=eval_method,
    item_metadata=ITEM_METADATA,
).run()
