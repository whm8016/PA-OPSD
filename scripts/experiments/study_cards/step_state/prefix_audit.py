"""Confirm teacher screening under the no-cache forward pass used for training; students stay fixed."""
import numpy as np
from scipy.special import log_softmax
from .transport import launch,access,validate
from .launch_train import sources
from .io import read,rows,write,sha,use,lines
from .lesson_score import report
from .coach import annotated
from . import DIR,ROOT

def run(out,mode,screen,previous=None):
    baseline=read(use(screen,'verified.json'))
    path=baseline['panel']
    profiles=rows(use(screen,'samples.jsonl'))
    candidate=baseline['priority']
    info=read(use(path,'checks.json'))
    records={x['i']:x for x in annotated(info['source']) if x['part']=='validate'}
    messages={(e['i'],e['order'],e['arm']):e for e in rows(use(path,'samples.jsonl'))}
    tasks=[]
    if mode=='smoke':profiles=profiles[:4]
    tracks=['plain']+[c+'_'+arm for c in candidate for arm in ('note','blank')]
    for arm in tracks:
        for r in profiles:
            x=messages[r['i'],r['order'],arm]
            tasks.append(dict(x,model=r['model'],prefix=[15+int(t) for t in r['from_code'][:2]]))
    assert len(tasks)%4==0
    files=dict(sources(),**{'check_gpu.py':DIR/'check_gpu.py'})
    signatures={k:sha(v) for k,v in files.items()}
    if mode!='smoke':
        prior=read(use(previous,'verified.json'))
        assert mode=='full' and prior['check_code']==signatures and prior['screen']==screen
        validate(previous)
    spec=dict(mode=mode,src=signatures,n=len(tasks),screen=screen)
    launch(out,path,tasks,spec,files,f'{access.PY} -u check_gpu.py {access.MODEL}',1700)
    z=rows(out/'result/audit.jsonl')
    assert len(z)==len(tasks) and read(out/'result/done.json')['updates']==0
    changes=[];bias=[]
    kept=[]
    for a,b in zip(tasks,z,strict=True):
        assert all(a[k]==b[k] for k in ('i','order','arm','model')) and np.all(np.isfinite(b['z']))
    for j,r in enumerate(profiles):
        for i,arm in enumerate(tracks):
            v=z[j+len(profiles)*i]
            assert (v['i'],v['order'],v['model'],v['arm'])==(r['i'],r['order'],r['model'],arm)
            obs=r['metrics'][arm]
            gold=np.array(r['truth'])
            logits=np.array(v['z'])
            nll=-log_softmax(logits,-1)[np.arange(3),gold]
            hit=logits.argmax(1)
            bias+=list(np.abs(nll-obs['nll']))
            changes+=list(hit!=obs['teacher'])
            kept.append(dict(i=r['i'],arm=arm,model=r['model'],order=r['order'],old=obs['nll'],now=nll.tolist()))
            obs.update(nll=nll.tolist(),teacher=hit.tolist())
    lines(out/'paired.jsonl',kept)
    result=dict(screen=screen,check_code=signatures,n=len(tasks),moves=int(np.sum(changes)),count=len(changes),
        mad=float(np.mean(bias)),worst=float(max(bias)),plan=sha(ROOT/'经验验证复算.md'),api=0)
    print(result)
    if mode=='full':
        reports={k:report(k,profiles,records)[1] for k in candidate}
        qualified=[k for k in baseline['accepted'] if reports[k]['pass_rule']]
        note=qualified[0] if qualified else None
        key=note or baseline['guard']
        print(note,key,{k:v['nll'] for k,v in reports.items()})
        result.update(lesson=baseline['lesson'],stats=reports,note=note,guard=key,accepted=qualified)
    write(out/'verified.json',result)
