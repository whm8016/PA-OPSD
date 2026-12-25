"""Reconstruct which bracketed IDs were available in a card and how far from the current ID."""
from . import *
from .plan import DATA, SPECS,verify
from .parent import assign,records,raw,combine,ARMS as ONLINE
from .tables import row,save,tab,names
import sys
RULE=R/'同题正误核查约定.md'

def checked():
    plan=verify()
    dev=rows(DATA/'dev.jsonl')
    m=read(R/'ratings01/verified.json')
    b=R/'blind01'
    assert sha(b/'binding.json')==m['blinded'] and sha(R/'ratings01/verdicts.jsonl')==m['verdicts']
    for fn in ('key.json','masked.jsonl'):
        assert read(b/'binding.json')['files'][fn]==sha(b/fn)
    keys=read(b/'key.json'); survey=rows(b/'masked.jsonl')
    assert [s['id'] for s in dev]==plan['dev'] and len(survey)==len(dev)==140
    result={}
    for x in rows(R/'ratings01/verdicts.jsonl'):
        i=x['i'];model=x['arm'];s=dev[i-1];d=survey[i-1];u=(i,model)
        assert i==d['i'] and s['id']==x['id'] and d['current']==header(s) and d['old']==card(s)['可引用历史']
        assert x['q']==d['q']==qid(s) and x['response']==d['answers'][keys[str(i)][model]] and u not in result
        result[u]=x
    assert set(result)=={(i,k) for i in range(1,141) for k in SPECS}
    return dev,survey,keys,result

def relative(current,numbers):
    return {s:int(s)-int(current) for s in numbers}

def count(values):
    summary=combine(values)
    for k in ['old','in_card','outside','earlier','same_time','absent']:
        for d,sign in [(-1,'prev'),(1,'next')]:
            sub=[z for z in values if d in relative(z['q'],z[k]).values()]
            summary[k+'_'+sign]=dict(n=len(sub),current=len({z['q'] for z in sub}),index=[z['i'] for z in sub])
    summary['outside_both']=sum(bool(z['earlier']) and bool(z['same_time']) for z in values)
    summary['other_absent']=[z['i'] for z in values if any(abs(v)!=1 for v in relative(z['q'],z['absent']).values())]
    return summary
def run(tag):
    out=R/tag;out.mkdir()
    dev,survey,keys,alltext=checked()
    pd=R/'parent01'
    assert sha(pd/'details.jsonl')==read(pd/'verified.json')['files']['details.jsonl']
    b=read(R/'boundary01/verified.json')['actual']['dev']
    assert sha(raw/'dev_prompts.jsonl')==b['archive'] and sha(DATA/'dev.jsonl')==b['actual']
    pool={u['sample_id']:u for u in rows(raw/'dev_prompts.jsonl')}
    ref=R/'numbers02'
    assert sha(ref/'deployment.jsonl')==read(ref/'verified.json')['deployment']
    saved={(u['i'],u['arm']):u for u in rows(ref/'deployment.jsonl')}
    obs=[]
    for i,s in enumerate(dev,1):
        a,t=records(pool[s['id']],qid(s))
        for k in SPECS:
            x=alltext[i,k];z=assign(s,x['response'],a,t)
            assert all(saved[i,k][key]==z[key] for key in saved[i,k] if key in z)
            for prev,key in [('visible','in_card'),('outside','outside'),('recoverable','earlier'),('tied','same_time'),('never','absent')]:
                assert set(x[prev])==set(z[key]),(i,k,key)
            obs.append(dict(i=i,q=qid(s),arm=k,strict=x['strict'],card_size=len(survey[i-1]['old']),
                history_errors=x['local']['wrong_facts'],source=x['response'],diff=relative(qid(s),z['old']),**z))
    parent=rows(pd/'details.jsonl')
    def group(stage):
        return [dict(i=p['i'],q=p['q'],**(p['parent'] if stage=='parent' else p['online'][stage])) for p in parent]
    stats={mode:{k:count([z for z in obs if z['arm']==k and (mode=='all' or z['strict'])]) for k in SPECS}
           for mode in ['all','strict']}
    stats['fit']={k:count(group(k)) for k in ['parent',*ONLINE]}
    for k in SPECS:
        old=[z for z in obs if z['arm']==k and z['old']]
        current=stats['all'][k]
        current.update(wrong_with_id=sum(z['history_errors'] for z in old),
            wrong_without_id=sum(z['history_errors'] for z in obs if z['arm']==k and not z['old']))
        assert current['n']==140 and stats['strict'][k]['n']==72
    s=stats['all']['b0']; assert s['absent']==14 and s['absent_prev']['n']==11
    lines(out/'records.jsonl',obs);dump(out/'summary.json',stats)
    dump(out/'verified.json',dict(fit=128,dev=140,n=len(obs),api=0,program=sha(__file__),rule=sha(RULE),
         parent=sha(pd/'verified.json'),deploy=sha(ref/'verified.json'),archive=b['archive'],raters=sha(R/'ratings01/verified.json'),
         files={p.name:sha(p) for p in out.iterdir()}))
    print(s['absent_prev'],s['absent_next'],s['other_absent'])
if __name__=='__main__':run(*sys.argv[1:])
