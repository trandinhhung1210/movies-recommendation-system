"""Chạy từ root project: python evaluation_layer/classes/verification/check_evaluation.py"""
import math
import sys
from pathlib import Path
import numpy as np

# Cho phép truyền root project khi kiểm tra chapter riêng.
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(root.resolve()))
from implement.eval_methods import BaseMethod, StratifiedSplit, ranking_eval
from implement.metrics import Recall, NDCG

checks = []
def check(name, condition):
    assert condition, name
    checks.append(name)
def raises(name, callback, kind=ValueError):
    try:
        callback()
    except kind:
        checks.append(name)
    else:
        raise AssertionError(name)

class FixedModel:
    name = 'Fixed ranking (verification only)'
    is_fitted = False
    def fit(self, train_set):
        self.uid_map, self.iid_map = train_set.uid_map, train_set.iid_map
        self.num_users, self.num_items = train_set.num_users, train_set.num_items
        self.is_fitted = True
        return self
    def transform(self, test_set):
        return self
    def rank(self, user_idx, item_indices, k=-1):
        return tuple(item_indices), np.zeros(len(item_indices))

check('Recall example', Recall(2).compute({'a','c'}, ['b','a','c']) == .5)
check('NDCG example', math.isclose(NDCG(2).compute({'a','c'}, ['b','a','c']), .38685280723454163))
train = [('u1','a',5.), ('u2','b',4.), ('u2','c',3.)]
test = [('u1','b',5.), ('u1','new',5.), ('u2','a',5.)]
m = BaseMethod().build(train, test)
check('Unknown test item filtered', len(m.test_set.uir_tuple[0]) == 2)
check('Shared mappings', m.train_set.uid_map == m.test_set.uid_map and m.train_set.iid_map == m.test_set.iid_map)
check('Training statistics', m.train_set.min_rating == 3 and m.train_set.max_rating == 5 and m.train_set.global_mean == 4)
model = FixedModel()
result, validation = m.evaluate(model, [Recall(1), NDCG(1)])
check('Result contract', validation is None and result.metric_avg_results == {'Recall@1':1., 'NDCG@1':1.})
check('Diagnostics', m.diagnostics['evaluated_users'] == 2)
avg, user = ranking_eval(model, [Recall(1)], m.train_set, m.test_set)
check('Module function contract', avg == [1.] and len(user[0]) == 2)
raises('Unfitted model', lambda: ranking_eval(FixedModel(), [Recall(1)], m.train_set,m.test_set))
raises('Empty metrics evaluate', lambda: m.evaluate(model, []))
check('Empty metrics ranking_eval', ranking_eval(model, [], m.train_set,m.test_set) == ([],[]))
raises('Duplicate metric names', lambda: m.evaluate(model,[Recall(1),Recall(1)]))
raises('Invalid K',lambda: Recall(0))
raises('Duplicate ranking',lambda: Recall(2).compute({'a'},['a','a']))
raises('Train/test overlap',lambda: BaseMethod().build(train,[train[0]]))
raises('All unknown test',lambda: BaseMethod().build(train,[('u1','unknown',5.)]))
raises('No positive users',lambda: BaseMethod(rating_threshold=6).build(train,test).evaluate(FixedModel(),[Recall(1)]))
data=[(u,i,5.) for u in ['u1','u2','u3'] for i in ['a','b','c','d']]+[('single','a',4.)]
s1=StratifiedSplit(data,seed=42); s2=StratifiedSplit(data,seed=42)
a,b=s1.split(data);c,d=s2.split(data)
check('Deterministic split',a==c and b==d)
check('All users retained in train', {r[0] for r in a} == {r[0] for r in data})
check('Singleton retained in train',('single','a',4.) in a and all(r[0]!='single' for r in b))
check('Disjoint split',not {(u,i) for u,i,_ in a} & {(u,i) for u,i,_ in b})
raises('Invalid test size',lambda: StratifiedSplit(data,test_size=1))
for name in checks: print('PASS:',name)
print(f'{len(checks)} checks passed. Synthetic data; no MF/Cornac benchmark.')
