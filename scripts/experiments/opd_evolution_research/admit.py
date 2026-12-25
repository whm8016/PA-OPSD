"""Apply the text-sealed screen exactly once. Pass only the recorded candidate to another seed."""
from .common import *
from .score import paired
from collections import Counter,defaultdict
import re

def norm(v):
    return ''.join(v.split())

def parse_claims(file,meta,groups):
    header,*entries=file.read_text('utf8').splitlines()
    assert header==meta['sha']
    texts={int(k):v for g in groups for k,v in g['answers'].items()}
    reviewed={}
    for line in entries:
        if not line or line.startswith('#'):continue
        off,*cells=line.split()
        for i,cell in enumerate(cells,int(off)):
            c,_,piece=cell.partition('/')
            assert i not in reviewed and c in {'P','F'} and ((c=='F')==bool(piece))
            assert norm(piece) in norm(texts[i]),(i,piece)
            reviewed[i]=piece
    assert set(reviewed)==set(texts)
    return reviewed

def check(t):
    return all(t['lesson']['unsupported']<t[a]['unsupported']
        and t['lesson']['joint_ok']>t[a]['joint_ok']
        and t['lesson']['error']<=t[a]['error'] for a in ['continue','neutral'])

def run(out,math,claims,parent):
    fact=read(use(math,'info.json'))
    meta=read(use(fact['mask'],'info.json'))
    stage=read(use(fact['source'],'verified.json'))
    assert stage['mode']=='full' and stage['ok'] and stage['scope']=='screen'
    screen=stage['panel']
    frozen=read(use(screen,'info.json'))
    assert stage['dataset']==sha(use(screen,'tasks.jsonl'))
    assert frozen['plan']==sha(use(screen,'plan.json'))
    plan=read(use(screen,'plan.json'))
    assert plan['rule']=='strict_v1' and frozen['extra']==45
    assert plan['sha']==sha(use(frozen['source'],'samples.jsonl'))
    assert frozen['first']=='fit42_ok01'
    file=DATA/(claims+'.txt')
    grouped=rows(use(fact['mask'],'samples.jsonl'))
    reviewed=parse_claims(file,meta,grouped)
    items=rows(use(math,'samples.jsonl'))
    roles=read(use(frozen['roles'],'info.json'))
    assert sorted(set(v['idx'] for v in items))==roles['validation']
    assert not set(roles['fit'])&set(roles['validation'])
    g=defaultdict(dict)
    for x in items:
        evidence=reviewed[int(x['code'])]
        x['excerpt']=evidence
        x['unsupported']=int(bool(evidence))
        x['joint_ok']=x['finished']*(1-x['unsupported'])
        assert x['arm'] not in g[x['idx']]
        g[x['idx']][x['arm']]=x
    keys=('unsupported','joint_ok','finished','ok','error','answer','uncertain','capped','empty')
    assert len(items)==66 and len(g)==22 and all(set(v)==set(frozen['conditions']) for v in g.values())
    t={a:{k:sum(v[a][k] for v in g.values()) for k in keys} for a in frozen['conditions']}
    diffs={}
    for a in ('continue','neutral'):
        ds=[{k:v['lesson'][k]-v[a][k] for k in keys}|{k:v[a][k] for k in ('idx','q','cluster')} for v in g.values()]
        diffs[a]=paired(ds,keys)|dict(inc={k:sum(x[k]>0 for x in ds) for k in keys},dec={k:sum(x[k]<0 for x in ds) for k in keys})
    verdict=check(t)
    cert=read(use(parent,'verified.json'))
    assert cert['ok'] and cert['phase']=='first' and cert['mode']=='formal'
    assert all(cert[k]==frozen[k] for k in ('freeze','gate','teacher_mode'))
    seed=cert['seed']
    kin=read(use(parent,'weights.json'))['live_'+seed]
    if verdict:
        (out/'teaching.jsonl').write_bytes(use(screen,'teaching.jsonl').read_bytes())
    lines(out/'samples.jsonl',items)
    write(out/'comparisons.json',diffs)
    (out/'claims.txt').write_bytes(file.read_bytes())
    write(out/'admit.json',dict(eligible=verdict,gate=cert['gate'],freeze=cert['freeze'],parent=kin,
         seed=seed,parent_stage=parent,screen=screen,math=math,claims=sha(file),plan=frozen['plan'],decision=plan['admission'],
         totals=t,reviewer='Codex, single reviewer, masked arithmetic and records only',api=0,steps=0))
    print('admit',verdict,seed,t)
