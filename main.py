"""Hệ thống gợi ý items theo user."""

from cornac.models import MF
from cornac.eval_methods import StratifiedSplit
from cornac.datasets import movielens
from implement.serving.app import App


SEED = 3005
FMT = "UIRT"

DATA = movielens.load_feedback(fmt=FMT, variant="100K")

model = MF(seed=SEED)

eval_method = StratifiedSplit(data=DATA, seed=SEED, fmt=FMT)

App(data=DATA, model=model, eval_method=eval_method).run()