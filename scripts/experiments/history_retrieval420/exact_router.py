"""Exact membership for revised training citations. CLI consumes public inputs only."""
import json,argparse,joblib
from pathlib import Path
from .exact_forest import Harness as Binary, validate, prepare, candidates, display, diagnose, read, sha
from .exact_nested import setrow

def decide(pos,scores,first,group,mask):
    # Two examples require a jointly predicted pair. Two high individual scores do not suffice.
    pair=[p for j,p in enumerate(group) if mask&(1<<j)]
    if len(pair)==2 and int(mask)<(1<<len(group)):
        return pair
    if not pos:return []
    i=max(range(len(pos)),key=lambda j:scores[j])
    return [pos[i]] if scores[i]>=first else []

class Harness:
    def __init__(self,bundle):
        folder=Path(bundle)
        pins=read(folder/'router.json')
        root=Path(__file__).parent
        if any(sha(root/k)!=v for k,v in pins['code'].items()) or any(sha(folder/k)!=v for k,v in pins['assets'].items()):
            raise ValueError('Inconsistent router snapshot')
        self.engine=Binary(folder/'membership','revised')
        self.direct=joblib.load(folder/'set.joblib')
        self.first=pins['first']
    def predict(self,row):
        base=self.engine.base
        r=prepare(validate(row),base.paths)
        ps,x=candidates(r,'revised')
        s=self.engine.model.predict_proba(x)[:,1] if ps else []
        group,feat=setrow(r)
        code=int(self.direct.predict([feat])[0])
        pos=decide(ps,s,self.first,group,code)
        return display(r,pos,diagnose(r['v'],base.model),'joint_pair_v1')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['bundle','input','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    h=Harness(a.bundle)
    with a.input.open(encoding='utf8') as f,a.output.open('x',encoding='utf8') as g:
        for line in f:
            print(json.dumps(h.predict(json.loads(line)),ensure_ascii=False),file=g)
