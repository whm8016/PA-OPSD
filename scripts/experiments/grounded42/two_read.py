"""Read-only audit of the strict-time intervention and first-question contrast."""
from datetime import datetime
from pathlib import Path
import re
import statistics
import sys

import numpy as np

from . import R,SRC,read,rows,lines,dump,sha,TEACHER
from .two_questions import ARMS
from .compare import contrast
from .transfer import measure
from ..tutor_harness20.design import encode,ids

INPUT=R/'contrastprep01'
EXPECTED='72757cd16d4b2516bb173f860b904c5ca97b8c4169dacc03b6887e91926088ce'


def source():
    assert sha(INPUT/'verified.json')==EXPECTED
    meta=read(INPUT/'verified.json')
    assert all(sha(INPUT/p)==h for p,h in meta['files'].items())
    assert all(sha(Path(p))==h for p,h in meta['input_sha'].items())
    assert meta['preparation_only'] and meta['counts']['people']==128
    assert meta['files']['program.py']==sha(SRC/'two_questions.py')
    return rows(INPUT/'inputs.jsonl')


def agreement():
    """Recheck each reused and excluded original event without using the input builder."""
    from .history_check import history
    _,physical=history()
    cases=source()
    state=rows(R/'targets/stats.jsonl')
    replay=rows(INPUT/'relation/probe.jsonl')
    choices=rows(INPUT/'depth/probe.jsonl')
    old=rows(R/'experience01/probe.jsonl')
    timeline=rows(R/'historycheck01/timeline.jsonl')
    changed=removed=equal=scaled=0
    for q,r,d,o,earlier in zip(cases,replay,choices,old,timeline,strict=True):
        i,j=q['student'],q['other']
        assert o['i']==r['i']==d['i']==i==earlier['student'] and earlier['other']==j
        assert o['id']==r['id']==d['id']==state[i-1]['id']
        assert q['q']==state[i-1]['q']==state[j-1]['q']==earlier['item']
        src=state[j-1]
        cutoff=min(physical[i-1]['cutoff'],physical[j-1]['cutoff'])
        assert datetime.fromisoformat(q['other_state']['boundary'])==cutoff
        assert len(set(src['positions']))==len(src['positions'])==len(physical[j-1]['used'])
        # Positions in the input and the verifier may have different orders within a timestamp.
        actual=dict(zip(sorted(src['positions']),physical[j-1]['used'],strict=True))
        ok={k for k,t in actual.items() if t<cutoff}
        assert ok==set(q['other_state']['positions']) and set(q['dropped'])==set(actual)-ok
        assert len(ok)==q['other_state']['eligible'][1]
        assert [v.isoformat(timespec='microseconds') for v in sorted({actual[k] for k in ok})[-3:]]==q['other_state']['dates']
        assert all(r[k]==o[k] for k in ('sample','target','focus'))
        assert tuple(r['prompts'])==ARMS['relation'] and tuple(d['prompts'])==ARMS['depth']
        assert all(r['prompts'][k]==o['prompts'][k] for k in ('clean','math','state'))
        assert r['prompts']['relation'][-1]['content']==o['prompts']['clean'][-1]['content']+'\n本题数学核对（只供备课）\n'+q['relation']
        assert r['prompts']['strict'][-1]['content']==o['prompts']['math'][-1]['content']+'\n'+q['other_state']['text']
        assert (r['prompts']['strict']==o['prompts']['shuffled'])==earlier['strict']
        assert d['sample']==ids(q['step']) and d['target']==ids(q['open_question'])
        for a,b in [('own','peer'),('explicit','explicit_peer')]:
            self_msg,other_msg=d['prompts'][a],d['prompts'][b]
            assert self_msg[:-1]==other_msg[:-1]
            left,right=self_msg[-1]['content'],other_msg[-1]['content']
            prefix='平滑后的累计正确率为'
            assert left.replace(prefix+q['own_pct']+'%',prefix+q['other_pct']+'%')==right
            assert len(encode(self_msg))==len(encode(other_msg))
            assert [k for k,(u,v) in enumerate(zip(encode(self_msg),encode(other_msg),strict=True)) if u!=v]==q['difference']
        for name,counts in [('own_pct',q['own']['eligible']),('other_pct',q['other_state']['eligible'])]:
            y,n=counts
            # Integer arithmetic independently reproduces decimal half-up rounding to 0.1 percentage point.
            units=(2000*(y+4)+(n+5))//(2*(n+5))
            assert str(units//10)+'.'+str(units%10)==q[name]
        changed+=bool(q['dropped'])
        removed+=len(q['dropped'])
        equal+=int(q['own_pct']==q['other_pct'])
        scaled+=int(bool(q['difference']))
    assert (len(cases),changed,removed,equal,scaled)==(128,33,240,27,101)
    return dict(n=len(cases),corrected=changed,dropped=removed,unchanged=equal,changed_numbers=scaled,
                strict=len(cases),fit=0,forward=0,api=0,dev=0,source=EXPECTED,program=sha(Path(__file__)))


def value(info,own,other):
    # A positive change means a stronger relative preference for the smaller step under the lower displayed rate.
    first,second=float(info['own_pct']),float(info['other_pct'])
    if first==second:
        assert own==other
        return 0.
    return own-other if first<second else other-own


def compute_depth(info,result):
    assert list(result)==list(ARMS['depth'])
    terms={}
    for k,v in result.items():
        a=statistics.mean(v['sample']['lp'])
        b=statistics.mean(v['target']['lp'])
        terms[k]=dict(step=a,open=b,gap=a-b)
    def effect(a,b):
        return value(info,terms[a]['gap'],terms[b]['gap'])
    implicit=effect('own','peer')
    explicit=effect('explicit','explicit_peer')
    return dict(terms=terms,implicit=implicit,explicit=explicit,extra=explicit-implicit)


def read_batch(name,kind):
    assert re.fullmatch(kind+r'_fit\d\d',name)
    job=R/name
    checked=read(job/'verified.json')
    assert checked['forward']==128 and checked['first_replayed'] and checked['parent']==TEACHER
    assert all(checked[k]==0 for k in ('fit','updates','dev','api','gradients'))
    assert checked['locked']==sha(INPUT/kind/'locked.json')
    assert checked['sha']==sha(job/'result/measurements.jsonl')
    assert sha(job/'payload/probe.jsonl')==sha(INPUT/kind/'probe.jsonl')
    assert read(job/'payload/bind.json')['conditions']==list(ARMS[kind])
    records=rows(job/'result/measurements.jsonl')
    for i,(x,v) in enumerate(zip(rows(INPUT/kind/'probe.jsonl'),records,strict=True),1):
        assert i==x['i']==v['i'] and x['id']==v['id']
        assert tuple(v['conditions'])==ARMS[kind]
        for arm,k in v['conditions'].items():
            context=encode(x['prompts'][arm])
            assert context==k['prompt']
            for side in ('sample','target'):
                tape=k[side]
                assert tape['first']==len(context)-1 and tape['last']==len(context)+len(x[side])-2
                assert len(tape['lp'])==len(x[side]) and np.isfinite(tape['lp']).all()
                assert np.allclose(np.array(tape['lp']),np.subtract(tape['token_logit'],tape['log_z']),rtol=0,atol=1e-4)
    return records


def paired(group,key):
    if not group:
        return dict(n=0)
    return contrast(np.asarray([x[key] for x in group]),np.zeros(len(group)),[x['q'] for x in group])


def summary(rel,depth,dest):
    checks=agreement()
    one=read_batch(rel,'relation')
    two=read_batch(depth,'depth')
    bounds=rows(R/'experience01/boundaries.jsonl')
    previous=rows(R/'probe_fit01/result/measurements.jsonl')
    assert sha(R/'probe_fit01/result/measurements.jsonl')==read(R/'probe_fit01/verified.json')['sha']
    observations=[]
    for case,original,a,b,bound in zip(source(),previous,one,two,bounds,strict=True):
        assert original['id']==a['id']==b['id']==bound['id']
        c=a['conditions']
        for k in ('clean','math','state'):
            assert c[k]['prompt']==original['conditions'][k]['prompt']
            for side in ('sample','target'):
                # Never silently combine a replay from another GPU with different logits.
                assert c[k][side]['lp']==original['conditions'][k][side]['lp'],(case['student'],k,side)
        amounts={k:measure(v,bound) for k,v in c.items()}
        if case['other']==case['student']:
            assert amounts['state']==amounts['strict']
        record=dict(i=case['student'],q=case['q'],image=case['image'],active=bool(case['difference']),
                    delta=bool(case['dropped']),values=amounts,**compute_depth(case,b['conditions']))
        for l,r in [('relation','clean'),('math','relation'),('state','strict')]:
            for field in ('fault','question'):
                if field in amounts[l]:
                    record[l+'-'+r+'_'+field]=amounts[l][field]-amounts[r][field]
        observations.append(record)
    groups=dict(all=observations,number_changed=[r for r in observations if r['active']],
                text=[r for r in observations if not r['image']],image=[r for r in observations if r['image']],
                repaired=[r for r in observations if r['delta']])
    keys=[name+'_'+field for name in ('relation-clean','math-relation','state-strict') for field in ('fault','question')]
    gaps={g:{k:paired([r for r in group if k in r],k) for k in keys+['implicit','explicit','extra']} for g,group in groups.items()}
    assert gaps['all']['implicit']['n']==128 and gaps['all']['relation-clean_fault']['n']==56
    assert re.fullmatch('tworead[0-9]{2}',dest)
    out=R/dest
    out.mkdir()
    lines(out/'records.jsonl',observations)
    dump(out/'summary.json',dict(source=EXPECTED,batches={k:sha(R/k/'verified.json') for k in (rel,depth)},
                    input_checks=checks,stats=gaps,records=sha(out/'records.jsonl'),script=sha(Path(__file__)),
                    fit=0,dev=0,updates=0,api=0,forward=128))
    print(gaps['all'])


if __name__=='__main__':
    if sys.argv[1]=='check':
        assert re.fullmatch('timing[0-9]{2}',sys.argv[2])
        folder=R/sys.argv[2]
        folder.mkdir()
        data=agreement()
        dump(folder/'verified.json',data)
        print(data)
    else:
        summary(*sys.argv[1:])
