"""Tái tạo benchmark trong slide; truyền root project ở argv[1]."""
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from implement.datasets import movielens
from implement.models import MF, Recommender
from implement.eval_methods import StratifiedSplit
from implement.metrics import Recall, NDCG
from implement.serving.app import App

data = movielens.load_feedback(str(root / 'data/ratings.csv'))
metadata = movielens.load_movies(str(root / 'data/movies.csv'))
method = StratifiedSplit(data, seed=3005)
train, raw_test = method.split(data)
model = MF(seed=3005)
start = time.perf_counter()
result, validation = method.evaluate(model, [Recall(10), NDCG(10)])
elapsed = time.perf_counter() - start
output = []
app = App(data, model, method, item_metadata=metadata, output_fn=output.append)
with TemporaryDirectory() as folder:
    model.save(folder)
    saved = sorted((Path(folder) / model.name).glob('*.pkl'))[-1]
    app._served_model = Recommender.load(str(saved))
    app._serve_request('1', 5)
report = dict(seed=3005, test_size=.2, threshold=4, k=10, factors=10,
              epochs=20, learning_rate=.01, regularization=.02, use_bias=True,
              ratings=len(data), users=method.train_set.num_users,
              train_items=method.train_set.num_items, train=len(train),
              test_raw=len(raw_test), test_known=len(method.test_set.uir_tuple[0]),
              metrics=result.metric_avg_results, diagnostics=method.diagnostics,
              fit_and_evaluate_seconds=elapsed, service_output=output)
target = Path(__file__).with_name('mf-results.json')
target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(target.read_text())
