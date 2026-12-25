"""All model jobs keyed by exact messages and token sequences; identical inputs are deduplicated."""
from .common import *
from .binding import NAMES,kinds,request_id,candidates,message_hash,messages,decision,math_input,intro_input
from .cohort import PRE
from tokenizers import Tokenizer
from functools import lru_cache
import itertools
@lru_cache(maxsize=1)
def encoder():
    assert load(pin('decision_accept01'))['tokenizer']==sha(TOKENIZER)
    return Tokenizer.from_file(str(TOKENIZER))
def encode(s):return encoder().encode(s,add_special_tokens=False).ids
def design(mode):
    files=['binding','cohort','panels','events','worker']+(['math_cards'] if mode=='math' else [])
    return {k:sha(HERE/(k+'.py')) for k in files}
def sample(group,gate):
    check=load(pin(gate,root=NEW));assert check['plan']==sha(PRE) and check['n']==27
    assert check['gate']==sha(HERE/'binding.py') and check['source']==sha(HERE/'cohort.py')
    data=rows(pin(check['roster'],'samples.jsonl',NEW))
    assert group in ['train','dev']
    return [a for a in data if a['split']==group]
def panel_arm(t,arm):
    public=messages(t,arm);letters=kinds(arm)
    options=[[encode(a)[0] for a in f] for f in letters]
    assert all(len(encode(a))==1 for f in letters for a in f)
    return dict(messages=public,ids=public_ids(encoder(),public),letters=letters,options=options)
def save_task(tasks,x):
    identifier=message_hash(x)
    if identifier not in tasks:tasks[identifier]=dict(key=identifier,**x)
    else:assert tasks[identifier]==dict(key=identifier,**x)
    return identifier
def plan_jobs(group):
    roster=[];tasks={}
    for t in group:
        for arm in NAMES:
            key=save_task(tasks,panel_arm(t,arm))
            roster.append(dict(u=t['u'],q=t['q'],condition=arm,key=key,receipt=request_id(t,arm),
               mapping={code:c['event']['i'] for code,c in candidates(t,arm)}))
    return roster,tasks
def read_plans(group,stage):
    meta=load(pin(stage,root=NEW))
    assert meta['checked'] and meta['split']==group[0]['split'] and meta['mode']=='plan'
    assert meta['design']==design('plan')
    return {(t['u'],t['condition']):t for t in rows(pin(stage,'samples.jsonl',NEW))}
def speech_jobs(group,plans):
    roster=[];tasks={}
    m=read_plans(group,plans)
    def generate(user):
        return save_task(tasks,dict(messages=user,ids=public_ids(encoder(),user)))
    for t in group:
        for arm in ('own','total','other','none','low','high'):
            a=m[t['u'],arm]
            plan=a['choice'];link=decision(t,arm,plan,a['receipt'])
            assert link==a['link']
            body=generate(math_input(t,plan))
            intro=generate(intro_input(t,plan,link)) if arm=='own' and link['status']=='accepted' else None
            roster.append(dict(u=t['u'],q=t['q'],condition=arm,key=body,intro=intro,plan=plan,link=link))
    return roster,tasks
def construct(mode,group,*params):
    if mode=='plan':return plan_jobs(group)
    if mode=='speech':return speech_jobs(group,*params)
    assert mode=='math'
    from .math_cards import make
    return make(group,*params)
def run(out,mode,split,gate,*params):
    group=sample(split,gate)
    roster,tasks=construct(mode,group,*params)
    assert len(group)==(6 if split=='train' else 21)
    assert all(1<=len(x['ids'])<2048 for x in tasks.values())
    assert set(x['key'] for x in roster)|{x['intro'] for x in roster if x.get('intro')}==set(tasks)
    dump(out/'samples.jsonl',roster)
    dump(out/'tasks.jsonl',tasks.values())
    z=dict(mode=mode,split=split,gate=gate,params=list(params),design=design(mode),plan=sha(PRE),worker=sha(HERE/'worker.py'),
        n=len(roster),unique=len(tasks),people=len(group),max_prompt=max(len(x['ids']) for x in tasks.values()),
        tasks=sha(out/'tasks.jsonl'),conditions=Counter(r['condition'] for r in roster),api=0,updates=0)
    write(out/'verified.json',z)
    print({k:v for k,v in z.items() if k not in ['worker','design','tasks','plan']})
