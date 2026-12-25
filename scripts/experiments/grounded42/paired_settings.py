"""Audit the single input changed by state vs math, and trim vs the original B."""
import re,sys
from pathlib import Path
from . import R,J,rows,read,sha,dump,START,TEACHER,EOS
from .demo_trace import load_job
from ..tutor_harness20.design import encode,ids

CASES={'state':(R/'state_fit03',R/'math_fit02'),'trim':(R/'trim_fit03',J/'b02')}


def pair(name):
    jobs=CASES[name]
    first,second=jobs
    a,b=[read(j/'verified.json') for j in jobs]
    assert a['steps']==b['steps']==32 and a['n']==b['n']==140
    assert a['student']!=b['student'] and a['teacher']==b['teacher']==TEACHER and a['start']==b['start']==START
    assert a['diagnosis_fixed_offline']==b['diagnosis_fixed_offline']
    for p in ('code.zip','gpu.py','learn.py','deterministic.py','dev.jsonl'):
        assert sha(first/'payload'/p)==sha(second/'payload'/p)
    pubs=[rows(j/'payload/fit.jsonl') for j in jobs]
    paths=[load_job(j) for j in jobs]
    assert all(len(v)==128 for v in [*pubs,*paths])
    state=rows(R/'targets/stats.jsonl')
    dif=0
    for i,(x,y,r,t,s) in enumerate(zip(*pubs,*paths,state,strict=True),1):
        assert x['id']==y['id']==r['id']==t['id']==s['id']
        assert x['public']==y['public'] and x['prediction']==y['prediction']
        assert r['prompt']==t['prompt']==encode(x['public'])
        for v,roll in ((x,r),(y,t)):
            assert roll['teacher']==encode(v['teacher'])
            assert roll['gold']==ids(v['content'])+[EOS] and roll['keep']==[1]*len(roll['gold'])
        if name=='state':
            assert x['content']==y['content'] and r['gold']==t['gold']
            m,n=x['teacher'],y['teacher']
            assert m[:-1]==n[:-1] and m[-1]==dict(n[-1],content=n[-1]['content']+chr(10)+s['text'])
            assert s['text'] and all(d<s['cutoff'] for d in s['dates'])
            dif+=r['teacher']!=t['teacher']
        else:
            assert x['teacher']==y['teacher'] and r['teacher']==t['teacher']
            assert y['content'].startswith(x['content'])
            dif+=x['content']!=y['content']
    assert dif==(128 if name=='state' else 127)
    # Common on-policy histories are guaranteed only until the first optimizer step.
    x,y=[z[:4] for z in paths]
    assert all(r['tokens']==t['tokens'] for r,t in zip(x,y,strict=True))
    nt=sum(len(r['tokens']) for r in x)
    different=sum(v!=w for r,t in zip(x,y,strict=True)
                  for v,w in zip(r['kl_gradient'],t['kl_gradient'],strict=True))
    if name=='state':
        assert all(r['ce']==t['ce'] and r['ce_gradient']==t['ce_gradient'] for r,t in zip(x,y,strict=True))
        assert different>0
    else:
        assert all(r['kl']==t['kl'] for r,t in zip(x,y,strict=True)) and different==0
    reply=[rows(j/'result/responses.jsonl') for j in jobs]
    same=0
    for i,j in zip(*reply,strict=True):
        assert all(i[k]==j[k] for k in ('id','prediction','prompt'))
        same+=i['tokens']==j['tokens']
    assert len(reply[0])==140
    return dict(controls=[p.name for p in jobs],files={p.name:sha(p/'verified.json') for p in jobs},
            public_same=128,fit=128,teacher_payload_changes=dif if name=='state' else 0,
            demo_changes=dif if name=='trim' else 0,first_equal_generations=4,
            first_kl_positions=nt,first_kl_norm_changed=different,dev_equal_prompts=140,
            dev_equal_outputs=same,teacher=TEACHER,start=START,student=[a['student'],b['student']])


def run(tag):
    assert re.fullmatch('pairscheck[0-9]{2}',tag)
    stats={k:pair(k) for k in CASES}
    p=R/tag
    p.mkdir()
    dump(p/'verified.json',dict(results=stats,program=sha(Path(__file__)),new_updates=0,api=0,gpu=0))
    print({k:(v['first_kl_norm_changed'],v['dev_equal_outputs']) for k,v in stats.items()})

if __name__=='__main__':run(*sys.argv[1:])
