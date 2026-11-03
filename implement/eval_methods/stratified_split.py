from math import isfinite
from numbers import Real
import random

from .base_method import BaseMethod


class StratifiedSplit(BaseMethod):
    def __init__(self, data, test_size: float = 0.2, seed: int = 42, rating_threshold: float = 4.0, fmt="UIR", exclude_unknowns=True, verbose=False):
        super().__init__(data=data, fmt=fmt, rating_threshold=rating_threshold, seed=seed, exclude_unknowns=exclude_unknowns, verbose=verbose)
        if isinstance(test_size, bool) or not isinstance(test_size, Real) or not isfinite(test_size) or not 0 < test_size < 1:
            raise ValueError("test_size must be a finite number between 0 and 1")

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        self._test_size = float(test_size)
        self._seed = seed
        train, test = self.split(data)
        self.build(train, test)

    def split(self, interactions):
        """Chia theo user; giữ ít nhất một tương tác của mỗi user trong train."""
        interactions = list(interactions)
        group={}
        self._validate_records(interactions)

        for row in interactions:
            user_id, item_id, rating = row
            if user_id not in group:
                group[user_id] = []
            group[user_id].append(row)
            
            
        rng=random.Random(self._seed)
        train=[]
        test=[]
        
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
            raise ValueError("No test interactions produced; each user needs at least two interactions")
        return train,test
