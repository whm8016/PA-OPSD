"""One public entry point. Only load a locally trusted release (joblib)."""
from pathlib import Path
import argparse,json,joblib
from importlib.metadata import version
from .live import cc,fields,NAMES,SLOT,writer
from .live_gpu import read,sha
from .official_pool import prepare
from .official_policy import predict
from .official_implicit import inspect
import numpy as np

def signature(folder):
    src=Path(__file__).parent
    files=[src/f'{n}.py' for n in ('official_live','official_policy','official_pool','official_implicit','live','live_coverage','embed','audit')]
    files.extend(src.parent/'study_cards'/f for f in ('classifier_content.py','trajectory.py','content_opsd.py','router_packet.py','harness/learn.py','harness/features.py'))
    return dict(version='official-prefix-2.0',features=NAMES,
                code={f.name:sha(f) for f in files},assets={f:sha(folder/f) for f in ('diagnosis.joblib','paths.json','policy.json')},
                dependencies={k:version(k) for k in ('numpy','scipy','scikit-learn','joblib')})

def apply(r,weights,model,threshold,profile):
    if profile not in ('compact','sft420'):raise ValueError('Invalid profile')
    ans=predict(r,weights,model,threshold)
    ans.update(profile=profile,support=[])
    if profile=='sft420':
        # Public deterministic recovery of legacy evidence; no label-conditioned insertions.
        earlier=[(i,h) for i,h in enumerate(r['h'],1) if i not in r['tied']]
        _,old,_=cc.features(r['now'],[t for _,t in earlier],(np.empty(0),np.empty(0)))
        src={t:i for i,t in earlier}
        extra=list(dict.fromkeys(src[t] for t in old[SLOT] if src[t] not in ans['positions']))
        ans['support']=extra
        msg=ans['public'][1]
        pre,body=msg['content'].split('学情记录\n',1)
        line,end=body.split('\n',1)
        card=json.loads(line)
        card['补充核对记录']=[r['h'][i-1] for i in extra]
        msg['content']=pre+'学情记录\n'+json.dumps(card,ensure_ascii=False)+'\n'+end
        ans['public'][0]['content']+='补充核对记录仅在更贴合当前题时选用，不要逐条罗列。'
    return ans

class Harness:
    def __init__(self,bundle):
        b=Path(bundle)
        if read(b/'release.json')!=signature(b):raise ValueError('Release mismatch')
        self.policy=read(b/'policy.json')
        self.paths=read(b/'paths.json')
        self.model=joblib.load(b/'diagnosis.joblib')
    def predict(self,row,profile='compact',mode='official',answer=None):
        r=prepare(row,self.paths,mode)
        out=apply(r,self.policy['weights'],self.model,self.policy['threshold'],profile)
        if answer:
            out.update(answer(out['public']))
            out['checks']=inspect(out['content'],r['now'],r['h'],out['positions']+out['support'],out['positions'])
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bundle','input','output','base','adapter'):
        p.add_argument('--'+k,type=Path,required=k not in ('base','adapter'))
    p.add_argument('--mode',choices=('official','strict'),default='official',help='official requires an upstream pre-current prefix')
    p.add_argument('--profile',choices=('compact','sft420'),default='compact')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    opt=p.parse_args()
    if bool(opt.base)!=bool(opt.adapter):p.error('Specify base and adapter together')
    h=Harness(opt.bundle)
    answer=writer(opt.base,opt.adapter,opt.device) if opt.base else None
    with opt.input.open(encoding='utf8') as src,opt.output.open('x',encoding='utf8') as dst:
        for line in src:
            result=h.predict(json.loads(line),opt.profile,opt.mode,answer)
            print(json.dumps(result,ensure_ascii=False),file=dst,flush=True)
if __name__=='__main__':main()
