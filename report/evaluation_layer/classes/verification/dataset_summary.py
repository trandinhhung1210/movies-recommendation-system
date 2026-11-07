"""Chạy từ root project để tái tạo số liệu dữ liệu và split trong chapter."""
import csv
import sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(root.resolve()))
from implement.eval_methods import StratifiedSplit
rows = [(r['userId'], r['movieId'], float(r['rating'])) for r in csv.DictReader(open(root / 'data/ratings.csv', encoding='utf-8'))]
users = Counter(u for u, i, r in rows)
items = {i for u, i, r in rows}
method = StratifiedSplit(rows, test_size=0.2, seed=42, rating_threshold=4.0)
train, test = method.split(rows)
known_test = list(zip(*method.test_set.uir_tuple))
for label, value in [
    ('ratings', len(rows)), ('users', len(users)), ('rated movies', len(items)),
    ('ratings per user min', min(users.values())), ('ratings per user max', max(users.values())),
    ('density', len(rows) / (len(users) * len(items))),
    ('train', len(train)), ('test before filtering', len(test)),
    ('test after filtering', len(known_test)), ('filtered interactions', len(test)-len(known_test)),
    ('train items', method.train_set.num_items),
    ('users with known positive test', len({u for u, i, r in known_test if r >= 4.0}))
]:
    print(f'{label}: {value}')
