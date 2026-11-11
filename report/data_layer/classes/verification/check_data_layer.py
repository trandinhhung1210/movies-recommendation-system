"""Chạy từ root project: python report/data_layer/classes/verification/check_data_layer.py"""
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(root.resolve()))

from implement.data import (
    Reader,
    Dataset,
    RecommendationSystemError,
    DataFormatError,
    EmptyDataError,
    UserNotFoundError,
    ItemNotFoundError,
)
from implement.datasets import movielens
from implement.utils import common

checks = []


def check(name, condition):
    assert condition, name
    checks.append(name)


def raises(name, callback, kind=Exception):
    try:
        callback()
    except kind:
        checks.append(name)
    else:
        raise AssertionError(name)


test_file = str(root / "tests" / "data.txt")
reader = Reader()
raw_data = reader.read(test_file, fmt="UIR", sep=",")
check("Reader default count", len(raw_data) == 5 and raw_data[0] == ("u1", "i1", 4.0))

bin_reader = Reader(bin_threshold=3.5)
bin_data = bin_reader.read(test_file, fmt="UIR", sep=",")
check("Reader binarization", bin_data[0][2] == 1.0 and bin_data[1][2] == 0.0)

freq_reader = Reader(min_item_freq=2)
freq_data = freq_reader.read(test_file, fmt="UIR", sep=",")
check("Reader frequency filter", len(freq_data) == 4 and ("u3", "i3", 1.0) not in freq_data)

ds = Dataset.from_uir(raw_data, seed=3010)
check("Dataset dimensions", ds.num_users == 3 and ds.num_items == 3 and ds.num_ratings == 5)
check("Dataset bidirectional ID mapping", ds.user_ids == ["u1", "u2", "u3"] and ds.item_ids == ["i1", "i2", "i3"])
check("Dataset 32-bit dtypes", ds.uir_tuple[0].dtype == np.int32 and ds.uir_tuple[2].dtype == np.float32)
check("Dataset lazy CSR matrix & alias", ds.csr_matrix.shape == (3, 3) and ds.csr_matrix is ds.matrix)
check("Dataset user_data grouping", ds.user_data[0] == ([0, 1], [4.0, 3.0]))
check("Dataset idx_iter batching", len(list(ds.idx_iter(5, batch_size=2, shuffle=False))) == 3)
check("Dataset uir_iter binary mode", np.allclose(next(ds.uir_iter(batch_size=2, binary=True))[2], [1.0, 1.0]))

for u_b, pos_b, neg_b in ds.uij_iter(batch_size=2, shuffle=False):
    for u, pos, neg in zip(u_b, pos_b, neg_b):
        watched = set(ds.user_data[u][0])
        assert pos in watched and neg not in watched
checks.append("Dataset uij_iter negative sampling")

err = DataFormatError("Thiếu cột", line_num=10, line_content="1,2")
check("Exception hierarchy & polymorphism", isinstance(err, RecommendationSystemError) and "Dòng 10" in str(err))
check("User/ItemNotFoundError", isinstance(UserNotFoundError("u99"), RecommendationSystemError) and isinstance(ItemNotFoundError("i99"), RecommendationSystemError))
raises("Invalid format raises ValueError", lambda: common.validate_format("XYZ", ["UIR", "UIRT"]), ValueError)
check("Common utils scale & safe_indexing", np.allclose(common.scale([1.0, 2.0, 3.0], 0.0, 1.0), [0.0, 0.5, 1.0]) and common.safe_indexing(["a", "b", "c"], [0, 2]) == ["a", "c"])

if (root / "data" / "ratings.csv").exists():
    ml_feedback = movielens.load_feedback(str(root / "data" / "ratings.csv"))
    ml_movies = movielens.load_movies(str(root / "data" / "movies.csv"))
    check("MovieLens feedback & metadata", len(ml_feedback) == 100836 and len(ml_movies) == 9742 and ml_movies["1"]["title"] == "Toy Story (1995)")

for name in checks:
    print("PASS:", name)
print(f"{len(checks)} checks passed for Data Layer and Dataset Layer.")
