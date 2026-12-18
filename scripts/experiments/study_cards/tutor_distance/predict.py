"""Replay individual public prompts using the selected estimator without privileged fields."""
from .prepare import data,packet,BASE,root,src,sys,Path,lines,dump
from .changes import changes
from ..harness.paired_fit import readout,design
from ..harness.features import fields
from scipy.sparse import hstack
import joblib,numpy as np

def check(p):
    m=data.read_json(p/'done.json')
    assert all(data.digest(p/k)==v for k,v in m['hashes'].items())
    return m

class Predictor:
    def __init__(self,folder):
        check(folder)
        self.model=joblib.load(folder/'model.joblib')
        self.name=data.read_json(folder/'selection.json')['chosen']
        assert data.read_json(folder/'config.json')['code']==data.digest(Path(__file__).with_name('fit.py'))
        assert data.read_json(BASE/'public01/done.json')['features']==data.digest(Path(__file__).with_name('changes.py'))

    def predict(self,x):
        pub=dict(sample_id=x['sample_id'],messages=x['messages'][:2])
        cur,h=packet.tb.cc.unpack(pub)
        stats=packet.tb.offline.history_statistics(h,cur)
        text,b,core,_,_=design(dict(hist=list(stats.values()),pool=[]),pub)
        delta,positions=changes(cur,h)
        tok,scale=self.model['transform']
        basic=hstack([tok.transform([text]),scale[0].transform([b]),.3*scale[1].transform([core])],format='csr')
        v=scale[2].transform([delta])
        result=dict(id=x['sample_id'],q=fields(cur)['qid'])
        for arm,k in [('base','0'),('fixed','0.3'),('selected',self.name)]:
            X=basic if k=='0' else hstack([basic,v*float(k)],format='csr')
            label=self.model['models'][k].predict(X)
            result[arm]=readout(self.model['tree'],np.array([core]),label)[0]
        return result,positions

def run(out,folder):
    f=BASE/folder
    engine=Predictor(f)
    out.mkdir()
    data.verify(src)
    test=data.read_jsonl(src/'stage2.jsonl')+data.read_jsonl(src/data.DEV_PROMPTS)
    precalc=data.read_jsonl(BASE/'public01/public.jsonl')[420:]
    expected=data.read_jsonl(f/'blind.jsonl')
    seen=[]
    for a,b,c in zip(test,precalc,expected,strict=True):
        msg=dict(sample_id=a['sample_id'],messages=a['messages'][:2])
        res,pos=engine.predict(msg)
        assert res==c and pos==b['positions'] and b['id']==a['sample_id']
        seen.append(res)
    assert len(seen)==280
    lines(out/'public_predictions.jsonl',seen)
    dump(out/'done.json',dict(code=data.digest(Path(__file__)),api=0,
        source=data.digest(f/'done.json'),hashes={'public_predictions.jsonl':data.digest(out/'public_predictions.jsonl')}))
    print('public replay',len(seen))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
