"""Default stable entry. Use only trusted local bundle assets."""
import argparse,json,joblib
from pathlib import Path
from threadpoolctl import threadpool_limits
from .rank_harness import binding as initial,validate,prepare,choose,features,diagnose,sha,read,writer,audit
from .rank_guard import final_card as render,rerank,enrich

def preference(r,ranking):
    pool=rerank(enrich(r,ranking))
    if len(pool)<2:return pool
    first,second=pool[:2]
    old,new=(r['h'][v['pos']-1] for v in pool[:2])
    more_specific=first['level']==0 and second['level']>0
    text_alternative=('image_' in old and 'image_' not in new and first['level']<2 and second['level']==2)
    if (more_specific or text_alternative) and second['p']>=.5*first['p']:
        return [second,first,*pool[2:]]
    return pool

def final_card(r,ranking,pred,paths,protocol,rule):
    if rule!={'profile':'teaching-v4','limit':2}:raise ValueError('Unsupported operating point')
    ordered=[{k:item[k] for k in ("q","pos","p")} for item in preference(r,ranking)]
    return render(r,ordered,pred,paths,protocol,dict(reorder=False,threshold=0.))


def binding(b):
    return dict(base=initial(b),code=sha(Path(__file__)),guard=sha(Path(__file__).with_name('rank_guard.py')),
                policy=sha(b/'guard.json'),version='teaching-v4')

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
