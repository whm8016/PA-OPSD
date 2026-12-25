"""Trace the same student conditioning histories in the CE and on-policy branches.

Descriptive, train-only replay. No inference, new loss, grade, or model selection.
"""
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from . import EOS, R, SRC, START, TEACHER, dump, fixture, lines, qid, read, rows, sha
from .compare import contrast
from ..tutor_harness20.design import encode, ids, tokenizer

ARMS=('clean', 'math', 'state', 'plain', 'process')
PAIRS=(('math','clean'), ('state','math'), ('process','plain'))


def alignment(gold, sample):
    """The token being predicted is *not* among the conditioning tokens."""
    assert gold and sample
    n=min(len(gold),len(sample))
    k=next((j for j in range(n) if sample[j]!=gold[j]),n)
    return dict(common=k, same_context=min(k+1,n), split=k if k<n else None)


def compare_prefix(seq, g, s, k):
    """The two lengths can use different kernels. Check, never assume, numerical agreement."""
    t,a=seq['target'],seq['sample']
    for z,x in ((t,g),(a,s)):
        assert len(z['token_logit'])==len(z['log_z'])==len(z['lp'])==len(x)
        assert z['first']==len(seq['prompt'])-1 and z['last']==z['first']+len(x)-1
    assert g[:k]==s[:k] and k<=min(len(g),len(s))
    n=min(k+1,len(g),len(s))
    def maxdiff(field,j):
        return max((abs(x-y) for x,y in zip(t[field][:j],a[field][:j],strict=True)),default=0.)
    gap=dict(log_z=maxdiff('log_z',n), equal_token=maxdiff('token_logit',k), logp=maxdiff('lp',k))
    if k==min(len(g),len(s)):return gap,None
    assert g[k]!=s[k]
    pg,ps=math.exp(t['lp'][k]),math.exp(a['lp'][k])
    assert 0<=min(pg,ps)<=max(pg,ps)<=1
    if not any(gap.values()):assert pg+ps<=1.00001
    return gap,dict(goal=pg,sampled=ps,margin=pg-ps)


def records():
    c=R/'clean_fit01'
    e=R/'experience01'
    w=read(R/'weight03/summary.json')
    t=read(c/'verified.json')
    assert t['steps']==32 and t['start']==START and t['teacher']==TEACHER and t['teacher_frozen']
    assert t['fit']==128 and t['first_replayed']
    assert sha(c/'result/rollouts.jsonl')==read(c/'returned.json')['files']['result/rollouts.jsonl']
    assert sha(c/'payload/learn.py')==w['autodiff']['learn']==read(R/'plan.json')['components']['learn.py']
    assert sha(e/'boundaries.jsonl')==read(e/'locked.json')['boundaries']==w['basis']
    root=R/'targets'
    assert sha(root/'stats.jsonl')==read(root/'state.json')['proof']
    assert sha(root/'matches.jsonl')==read(root/'matches.json')['picks']
    assert sha(SRC/'relations.tsv')==read(root/'math.json')['guide']
    results=[]
    streams=[]
    for tag in ('probe_fit01','focus_fit02'):
        home=R/tag
        v=read(home/'verified.json')
        src=home/'payload/probe.jsonl'
        assert sha(home/'verified.json')==w['files'][tag]
        assert v['parent']==TEACHER and v['updates']==v['api']==0 and v['forward']==128
        assert v['sha']==sha(home/'result/measurements.jsonl')
        assert read(home/'payload/bind.json')['sha']['probe.jsonl']==sha(src)
        streams.append(list(zip(rows(src),rows(home/'result/measurements.jsonl'),strict=True)))
    assert len(streams[0])==len(streams[1])==128
    new={arm:fixture(arm) for arm in ARMS[:3]}
    tok=tokenizer()
    for j,(orig,x,m,h,links) in enumerate(zip(new['clean'],rows(c/'result/rollouts.jsonl'),
             rows(e/'boundaries.jsonl'),rows(root/'stats.jsonl'),rows(root/'matches.jsonl'),strict=True)):
        assert orig['id']==x['id']==m['id']==h['id']==links['id']
        assert m['i']==links['i']==j+1 and qid(orig)==h['q']==m['q']==links['q']
        g,s=x['gold'],x['tokens']
        assert g==ids(orig['content'])+[EOS] and x['prompt']==encode(orig['public'])
        assert len(x['ce_gradient'])==len(g) and len(x['kl_gradient'])==len(s)
        assert min(x['ce_gradient'])>0 and min(x['kl_gradient'])>0 and x['keep']==[1]*len(g)
        a=alignment(g,s)
        stop=a['same_context']
        share=a['common']
        # Also count identical histories explicitly, independently of the LCP + 1 formula.
        assert [i for i in range(min(len(g),len(s))) if g[:i]==s[:i]]==list(range(stop))
        lo,hi=m['good']['start'],m['good']['end']
        assert 0<=lo<hi<=len(g)-1 and g[lo:hi]==m['good']['token_ids']
        z={}
        for data in streams:
            p,u=data[j]
            assert p['i']==u['i']==j+1 and u['id']==p['id']==x['id']
            assert p['sample']==s and p['target']==g[:-1]
            for k,v in u['conditions'].items():
                if k in z:assert k=='clean' and z[k]==v
                if k in ARMS:z[k]=v
        assert set(z)==set(ARMS) and x['teacher']==z['clean']['prompt']
        for k,ls in new.items():
            y=ls[j]
            assert all(orig[name]==y[name] for name in ('id','public','content','prediction'))
            assert encode(y['teacher'])==z[k]['prompt']
        probes={};differences={}
        for name in ARMS:
            gaps,pr=compare_prefix(z[name],g[:-1],s,min(len(g)-1,share))
            differences[name]=gaps
            if pr:probes[name]=pr
        assert len(probes)==(len(ARMS) if a['split'] is not None and a['split']<len(g)-1 else 0)
        if probes:
            assert a['split']==share and stop==share+1
        split=None if a['split'] is None else dict(position=share+1,prefix=tok.decode(g[:share]),
                goal=g[share],sampled=s[share],goal_text=tok.decode(g[share:share+1],skip_special_tokens=False),
                sampled_text=tok.decode(s[share:share+1],skip_special_tokens=False),
                ce_norm=x['ce_gradient'][share],kl_norm=x['kl_gradient'][share])
        results.append(dict(i=j+1,q=m['q'],common=share,matched=stop,ce=len(g),kl=len(s),
            ce_head=min(stop,8),kl_head=min(8,len(s)),question=hi-lo,start=lo+1,
            question_same=sum(i<stop for i in range(lo,hi)),split=split,prob=probes,gaps=differences,
            leaf_n=h['leaf'][1],same_math_n=h['same_math'][1],math_tag=h['math_coded'],
            link=links['can_link'],link_success=links['positive'],facts=h['eligible'],
            self_written=tok.decode(s),revised=orig['content']))
    assert len(results)==128 and len(set(r['q'] for r in results))==57
    assert sum(r['ce'] for r in results)==t['ce']==t['ce_active']
    assert sum(r['kl'] for r in results)==t['kl']==t['kl_active']
    return results

def summarize(r):
    z={k:sum(x[k] for x in r) for k in ('ce','kl','matched','ce_head','kl_head','question',
                                              'question_same','math_tag','link','link_success')}
    z.update(people=len(r),nq=len({x['q'] for x in r}),counts=dict(Counter(x['common'] for x in r)),
        any_question=sum(x['question_same']>0 for x in r),no_split=sum(x['split'] is None for x in r),
        disagreed_in_head=sum(bool(x['split'] and x['split']['position']<=8) for x in r))
    for field in ('leaf_n','same_math_n'):
        for k in [1,3]:
            z[field+str(k)]=sum(v[field]>=k for v in r)
    z['errors']={f:max(m[f] for x in r for m in x['gaps'].values()) for f in ('log_z','equal_token','logp')}
    keep=[x for x in r if x['prob']]
    z['covered']=len(keep)
    z['exact']=sum(not any(v for m in x['gaps'].values() for v in m.values()) for x in keep)
    q=[x['q'] for x in keep]
    if not keep:return z
    def a(k,f):
        return np.array([x['prob'][k][f] for x in keep],float)
    z['arms']={k:dict(goal=float(a(k,'goal').mean()),sampled=float(a(k,'sampled').mean()),
                     margin=float(a(k,'margin').mean()),favor=int(sum(a(k,'margin')>0))) for k in ARMS}
    z['pairs']={k+'-'+b:{f:contrast(a(k,f),a(b,f),q) for f in ('goal','sampled','margin')} for k,b in PAIRS}
    return z


def main(tag):
    assert re.fullmatch('begin[0-9]{2}',tag)
    out=R/tag
    out.mkdir()
    data=records()
    sums=summarize(data)
    lines(out/'rows.jsonl',data)
    pins={f:sha(R/f) for f in ['前文位置核对约定.md','targets/state.json','targets/matches.json',
                'weight03/summary.json','clean_fit01/verified.json','experience01/locked.json',
                'probe_fit01/verified.json','focus_fit02/verified.json']}
    dump(out/'verified.json',dict(plan=pins,script=sha(Path(__file__)),rows=sha(out/'rows.jsonl'),
         fit=128,dev=0,updates=0,gpu=0,api=0,summary=sums))
    print({k:v for k,v in sums.items() if k not in ('arms','pairs')})
    for k,v in sums.get('arms',{}).items():print(k,v)
    for k,v in sums.get('pairs',{}).items():print(k,v['margin'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main(*sys.argv[1:])
