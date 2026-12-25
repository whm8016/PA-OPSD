"""Offline replay of every alternative on an identical chat, with and without EOT."""
from .common import *
from .phrases import design,SLOTS
from .panels import encode
from .receipt import receive
import math

def rank(scores):
    ordered=sorted(scores,key=scores.get,reverse=True)
    gap=scores[ordered[0]]-scores[ordered[1]]
    # This tolerance is limited to summation dust; a tie is not counted as a successful decision.
    winner=ordered[0] if gap>1e-6 else '?'
    return dict(winner=winner,all=scores,margin=gap,near=gap<=.250001,
                tied=gap<=1e-6,top=[k for k in ordered if scores[ordered[0]]-scores[k]<=1e-6])
def score(x,src,answer):
    assert src['ids']==answer['ids']
    assert src['alternatives']==answer['tokens']
    a,b=answer['tokens'];size=len(a)
    assert len(b)==size>=3 and a[-1]==b[-1]==151645 and a[-2]==b[-2]==1773
    j=next(k for k,(m,n) in enumerate(zip(a,b)) if m!=n)
    assert j==answer['first'] and answer['start_logit']==x['length']-1 and answer['last_logit']==x['length']+size-2
    p,q=answer['logp']
    assert len(p)==len(q)==size and all(math.isfinite(s) and s<=0. for s in p+q)
    assert all(abs(i-k)<1e-4 for i,k in zip(p[:j],q[:j]))
    assert abs(p[j]-q[j]-answer['first_logits'][0]+answer['first_logits'][1])<1e-4
    return p,q
def run(out,gpu):
    info,g,roster,tasks,answers=receive(gpu)
    assert info['design']==design() and info['mode']=='math' and info['extension']=='phrases'
    rows_out=[];stats=Counter();keys=set();details=[];unique=set()
    for x in roster:
        common=None;label=x['which'];semantic=SLOTS[label]
        chosen={}
        for style in ('short','long'):
            tok={};lp={}
            for pair,k in x['jobs'][style]:
                keys.add(k);a=answers[k];t=tasks[k];ids=t['ids']
                if common is None:common=ids
                assert ids==common and len(ids)==x['length']
                p=score(x,t,a)
                for j,h in enumerate(pair):
                    z=x['options'][h][style]
                    assert z==t['texts'][j]
                    v=encode(z)+[151645]
                    assert v==a['tokens'][j]==tok.setdefault(h,v)
                    assert all(abs(left-right)<1.e-5 for left,right in zip(lp.setdefault(h,p[j]),p[j],strict=True))
                if k not in unique:
                    unique.add(k)
                    details.append(dict(key=k,style=style,first=a['first'],length=len(p[0]),n_input=len(ids),
                                        start=a['start_logit'],last=a['last_logit']))
            assert set(tok)==set(semantic) and len({len(v) for v in tok.values()})==1
            r=rank({h:sum(lp[h]) for h in semantic});without=rank({h:sum(lp[h][:-1]) for h in semantic})
            if style=='short':assert all(len(v)==3 for v in tok.values())
            assert sum(math.exp(q) for q in r['all'].values())<1.00001
            stats[style+'_eos_changes']+=r['winner']!=without['winner']
            stats[style+'_ties']+=r['tied']
            chosen[style]=dict(**r,no_eos=without,letters=x['options'][r['winner']]['short'][0] if not r['tied'] else '?')
        rows_out.append(dict(**x,**chosen))
    assert keys==set(tasks)==unique and len(rows_out)==info['n']
    assert len(g)==info['people'] and len(unique)==info['prompts']*4
    dump(out/'samples.jsonl',rows_out);dump(out/'positions.jsonl',details)
    write(out/'verified.json',dict(**info,gpu=gpu,receipt=sha(pin(gpu,root=NEW)),checked=True,stats=stats,verifier=sha(__file__)))
    print('positions',len(unique),'same prompts',len(rows_out),'actual prompt count',info['prompts'],stats)
