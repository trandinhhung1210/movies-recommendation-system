"""Kiểm tra App bằng test doubles; không đo chất lượng recommender."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from implement.serving.app import App
checks=[]
def check(name, condition):
    assert condition, name
    checks.append(name)
def raises(name, fn, kind):
    try: fn()
    except kind: checks.append(name)
    else: raise AssertionError(name)
def make(inputs=(), metadata=None):
    inputs=iter(inputs); lines=[]
    app=App([('1','A',5)], None, None, item_metadata=metadata,
            input_fn=lambda _: next(inputs), output_fn=lines.append)
    return app,lines
class Model:
    name='Test double'
    def recommend(self, user_id, k):
        if user_id!='1' or k>2: raise ValueError('invalid request')
        return ['A','B'][:k]
a,lines=make(['1','2'])
check('Valid input',a._read_recommendation_request()==('1',2))
a,lines=make(['','1','abc','1','0','1','2'])
check('Retry invalid inputs',a._read_recommendation_request()==('1',2) and len(lines)==3)
a,_=make(['q']); check('Quit at user',a._read_recommendation_request() is None)
a,_=make(['1','q']); check('Quit at K',a._read_recommendation_request() is None)
a,_=make(); check('End of input',a._read_recommendation_request() is None)
raises('Before load',lambda:a._serve_request('1',1),RuntimeError)
a._served_model=Model()
raises('Invalid boolean K',lambda:a._serve_request('1',True),ValueError)
a,lines=make(metadata={'A':{'title':'Movie A'}}); a._served_model=Model()
a._serve_request('1',1); check('Metadata title',lines[-1]=='1. Movie A')
a,lines=make(); a._served_model=Model(); a._serve_request('1',2)
check('Raw IDs without metadata',lines[-2:]==['1. A','2. B'])
a._serve_request('unknown',1); check('Unknown user handled','Không thể tạo gợi ý' in lines[-1])
a._serve_request('1',3); check('Excessive K handled','Không thể tạo gợi ý' in lines[-1])
a,_=make(metadata={});a._served_model=Model()
raises('Missing metadata',lambda:a._serve_request('1',1),KeyError)
a,lines=make(['1','1','q'],{'A':{'title':'Movie A'}})
folders=[]
def fake_load(folder): folders.append(folder); return Model()
a._train_and_load=fake_load; a.run()
check('Run cleanup',a._served_model is None and not Path(folders[0]).exists() and lines[-1]=='1. Movie A')
a,_=make(['1','1'],{}); a._train_and_load=fake_load
raises('Run propagates metadata failure',a.run,KeyError)
check('Cleanup after failure',a._served_model is None and not Path(folders[-1]).exists())
print('\n'.join('PASS '+c for c in checks)); print(f'{len(checks)}/{len(checks)} PASS')
