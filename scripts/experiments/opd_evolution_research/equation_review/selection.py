"""Admit at most one training-derived note. No privileged validation item can choose its own reminder."""
from .common import *
from .prepare import encode,prompt
from . import ship
from .ship import remote
from tokenizers import Tokenizer

PLAN='经验筛选口径.md'
VIEWS=['M','MN','ME']

def enrich(tok,t,notes):
    messages=t['msg']
    assert t['s'] in ('fit','screen')
    def add(s):
        return prompt(tok,[messages[0],dict(role='user',content=messages[1]['content']+s)])
    stem=t['private']['M']
    extended={k:stem+'\n复核笔记：'+s for k,s in notes.items()}
    budget=max(len(add(v)) for v in extended.values())
    extended={k:s+'◇'*(budget-len(add(s))) for k,s in extended.items()}
    ids={k:add(v) for k,v in extended.items()}
    assert len(ids['ME'])==len(ids['MN'])==budget
    assert t['head']['P']==add('') and t['head']['M']==add(stem)
    out=dict(t,private={'M':stem,**extended},head={'P':t['head']['P'],'M':t['head']['M'],**ids})
    return out

def plan(candidate):
    tok=Tokenizer.from_file(str(TOK))
    v=read(use(candidate,'verified.json'))
    assert v['plan']==sha(ROOT/PLAN) and v['api']==0 and v['training_only']
    assert set(v['notes'])=={'MN','ME'} and not any(re.search(r'\d',z) for z in v['notes'].values())
    tasks=[]
    for t in rows(use('inputs02','screen.jsonl')):
        case=enrich(tok,t,v['notes'])
        del case['gold']
        tasks.append(case)
    assert len(tasks)==23
    for field in ['u','cluster','q']:
        assert not {x[field] for x in tasks}&{x[field] for x in rows(use('inputs02','fit.jsonl'))}
    return tasks,v

def run(out,pre,candidate,mode,ok=''):
    tasks,v=plan(candidate)
    assert mode in ('select_smoke','select_full')
    files={**ship.sources(),'selection_gpu.py':DIR/'selection_gpu.py'}
    if mode=='select_smoke':tasks=tasks[:8]
    else:
        gate=read(use(ok,'verified.json'))
        assert gate['candidate']==candidate and gate['pass_technical'] and gate['mode']=='select_smoke'
        assert gate['src']=={k:sha(f) for k,f in files.items()}
    spec=dict(mode=mode,batch=8,views=VIEWS,experience=v['plan'],candidate=candidate,source=sha(use(candidate,'verified.json')))
    ship.run_payload(out,pre,spec,tasks,files,remote.PY+' -B -u selection_gpu.py '+remote.MODEL,1400)
