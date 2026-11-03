"""Our per-user holdout policy, not a drop-in copy of Cornac StratifiedSplit."""
from abc import ABC, abstractmethod
from math import isfinite
from numbers import Real
from typing import Hashable
import random
import numpy as np
from ..data import Dataset
Interaction = tuple[Hashable, Hashable, float]


class SplitStrategy(ABC):
    @abstractmethod
    def split(self, interactions: list[Interaction]) -> tuple[list[Interaction], list[Interaction]]:
        """Return raw train and test records."""
        raise NotImplementedError


class StratifiedSplit(SplitStrategy):
    def __init__(self, test_size: float = 0.2, seed: int = 42):
        if (
            isinstance(test_size, bool)
            or not isinstance(test_size, Real)
            or not isfinite(test_size)
            or not 0 < test_size < 1
        ):
            raise ValueError(
                "test_size must be a finite number between 0 and 1"
            )

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        self._test_size = float(test_size)
        self._seed = seed

    def split(self, interactions):
        """Group by USER, randomly hold out interactions within each group.

        For n >= 2:
            n_test = min(n - 1, max(1, floor(n * test_size)))
        For n == 1: put the interaction in train only.

        Never change the input list. Use a fresh local random.Random(seed) per call:
        repeated calls with identical input order must return identical output.
        No guarantee that every TEST ITEM appears in train.
        """
        group={}
        visited=set()
        
        for row in interactions:
            if not isinstance(row, (tuple, list)) or len(row) != 3:
                raise ValueError(
                    "Each interaction must contain "
                    "(user_id, item_id, rating)"
                )

            user_id, item_id, rating = row
            pair = (user_id, item_id)

            try:
                hash(pair)
            except TypeError as error:
                raise ValueError(
                    "User and item IDs must be hashable"
                ) from error

            if not isinstance(rating, Real) or not isfinite(rating):
                raise ValueError("Rating must be a finite number")

            if pair in visited:
                raise ValueError(
                    "Duplicate (user_id, item_id) pair found"
                )
            visited.add(pair)
            if user_id not in group:
                group[user_id] = []
            group[user_id].append(row)
            
            
        rng=random.Random(self._seed)
        train=[]
        test=[]
        user={}
        
        for selected in group.values():
            n=len(selected)
            if n==1:
                train.extend(selected)
                continue
            n_test=min(n-1,max(1,int(n*self._test_size)))

            index=set(rng.sample(range(n),n_test))
            for i,row in enumerate(selected):
                if i in index:
                    test.append(row)
                else:
                    train.append(row)
                    
        if not test:
            raise ValueError(
                "No test interactions produced; try a smaller test_size"
            )
        return train,test
        

    def build(self, interactions):
        """Chia dữ liệu và trả hai Dataset dùng chung mapping; bỏ unknown trong test."""
        train, test = self.split(interactions)
        train_set = Dataset.from_uir(train, seed=self._seed)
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
        test_set = Dataset(train_set.num_users, train_set.num_items, train_set.uid_map, train_set.iid_map, uir, seed=self._seed)
        return train_set, test_set
