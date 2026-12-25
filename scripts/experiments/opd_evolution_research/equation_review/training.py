"""Pin the probe and the offline V3 implementation. No evaluation examples on this host."""
from .common import *
from . import ship
from .ship import OLD,remote
from .prepare import encode
from tokenizers import Tokenizer

HERE=DIR.parents[1]/'action_distillation'
SEEDS=(42,314,2026)
PLAN='训练约定.md'
def train_files():
    return dict(ship.sources(),**{'v3.py':HERE/'v3.py','train.py':HERE/'train.py',
        'train_policy.py':OLD/'train_policy.py','train_equation.py':DIR/'train_equation.py',
        'objective.py':DIR/'objective.py'})

def ordered(panel,probe,seed):
    rec=read(use(probe,'verified.json'))
    assert rec['mode']=='probe' and rec['pass'] and rec['panel']==panel and rec['n']==119
    p,r,s,d=ship.verify(rec['folder'])
    assert rec['src']==s['src']=={k:sha(v) for k,v in ship.sources().items()}
    assert s['plan']==sha(ROOT/'研究约定.md')
    tasks=rows(use(panel,'fit_one.jsonl'))
    assert tasks==rows(p/'tasks.jsonl')
    d={x['i']:x['draft'] for x in rows(r/'samples.jsonl') if x['random']}
    assert len(d)==len(tasks)==len({x['q'] for x in tasks})==119
    batch=[]
    for t in sorted(tasks, key=lambda t:h(f"{seed}|{t['i']}")):
        z=d[t['i']]
        assert 0<len(z)<=36 and 151645 not in z[:-1] and (z[-1]==151645 or len(z)==36)
        assert t['s']=='fit'
        batch.append(dict(t,draft=z))
    return batch

def plan(seed,mode):
    assert seed in SEEDS and mode in ('update_smoke','first')
    panel='inputs02';probe='probe_check01'
    assert read(use('tests02','verified.json'))['passed']
    assert read(use('source_check01','verified.json'))['pass_all']
    assert read(use('probe_audit01','verified.json'))['mean']>0
    assert read(use('aspects01','stats.json'))['annotated']['vs_public']['ci'][0]>0
    tasks=ordered(panel,probe,seed)
    if mode=='update_smoke':
        assert seed==42
        tasks=tasks[:8]
    return dict(mode=mode,panel=panel,probe=probe,trial=seed,batch=4,ce=.5,rank=4,lr=1.e-4,
           arms=dict(ce='M',fixed='M',live='M'),parent=None,show=len(tasks),
           training=sha(ROOT/PLAN)),tasks

def reviewed(ok):
    check=read(use(ok,'verified.json'))
    assert check['passed'] and check['mode']=='update_smoke' and check['trial']==42
    p,_,s,_=ship.verify(check['folder'])
    assert check['src']==s['src'] and check['training']==sha(ROOT/PLAN)
    files=train_files()
    for k,f in files.items():
        if k in ('train_policy.py','v3.py','train.py'):
            files[k]=p/k
        assert sha(files[k])==s['src'][k],k
    return files

def run(out,pre,mode,seed,ok=''):
    cfg,tasks=plan(int(seed),mode)
    files=train_files() if mode=='update_smoke' else reviewed(ok)
    assert bool(ok)==(mode=='first')
    cmd=remote.PY+' -B -u v3.py equation-review '+remote.MODEL
    ship.run_payload(out,pre,cfg,tasks,files,cmd,1000 if mode=='update_smoke' else 3600)
