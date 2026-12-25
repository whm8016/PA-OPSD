"""Default stable entry. Use only trusted local bundle assets."""
import argparse,json,joblib
from pathlib import Path
from threadpoolctl import threadpool_limits
from .rank_harness import binding as initial,validate,prepare,choose,features,diagnose,sha,read,writer,audit
from .rank_guard import final_card

def binding(b):
    return dict(base=initial(b),code=sha(Path(__file__)),guard=sha(Path(__file__).with_name('rank_guard.py')),
                policy=sha(b/'guard.json'),version='content-rank-v3.1')

class Harness:
    def __init__(self,bundle):
        b=Path(bundle)
        if binding(b)!=read(b/'binding.json'):raise ValueError('Release integrity or environment mismatch')
        self.protocol=sha(b/'binding.json')
        self.rule=read(b/'guard.json')
        self.paths=read(b/'paths.json')
        self.model=joblib.load(b/'model.joblib')
        self.diagnosis=joblib.load(b/'diagnosis.joblib')
    def predict(self,row,answer=None):
        raw=validate(row)
        with threadpool_limits(1):
            r=prepare(raw,self.paths)
            result=final_card(r,choose(features(r),self.model),diagnose(r['v'],self.diagnosis),self.paths,self.protocol,self.rule)
        if answer is not None:
            if getattr(answer,'protocol',None)!=self.protocol:raise ValueError('Mismatched prompt profile')
            a=answer(result['public'])
            result['response']=audit(result,raw,a if isinstance(a,str) else a['content'])
        return result
    def check(self,row,prediction):
        raw=validate(row)
        out=self.predict(raw)
        for k in ['id','protocol','public']:
            if prediction[k]!=out[k]:raise ValueError('Input/response mismatch: '+k)
        return audit(out,raw,prediction['content'])

def main():
    p=argparse.ArgumentParser()
    for k in ('bundle','input','output','base','adapter','responses'):
        p.add_argument('--'+k,type=Path,required=k in ('bundle','input','output'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    if bool(a.base)!=bool(a.adapter) or (a.responses and a.base):p.error('Use either base plus adapter or recorded responses')
    h=Harness(a.bundle);answer=None
    if a.base:
        if read(a.adapter/'harness.json')['protocol']!=h.protocol:raise ValueError('Adapter does not match this release')
        answer=writer(a.base,a.adapter,a.device);answer.protocol=h.protocol
    with a.input.open(encoding='utf8') as src,a.output.open('x',encoding='utf8') as dst:
        if a.responses:
            with a.responses.open(encoding='utf8') as pred:
                for row,record in zip(src,pred,strict=True):
                    print(json.dumps(h.check(json.loads(row),json.loads(record)),ensure_ascii=False),file=dst)
        else:
            for row in src:
                print(json.dumps(h.predict(json.loads(row),answer),ensure_ascii=False),file=dst)
if __name__=='__main__':main()
