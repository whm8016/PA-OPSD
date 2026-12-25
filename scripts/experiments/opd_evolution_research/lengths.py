"""Descriptive transitions for the same frozen 96-token start and the longer continuation."""
from .common import *
from collections import Counter
import re
def run(out,cap,whole):
    def docs(stage):
        check=read(use(stage,'info.json'))['source']
        raw={(z['idx'],z['arm']):z['tokens'] for z in rows(use(check,'samples.jsonl'))}
        return {(z['idx'],z['arm']):dict(z,tokens=raw[z['idx'],z['arm']]) for z in rows(use(stage,'samples.jsonl'))}
    a=docs(cap);b=docs(whole)
    assert a.keys()==b.keys() and len(a)==96
    bank={v['idx']:v for v in rows(use('bank02','observations.jsonl'))}
    result=[];table={}
    for key,x in a.items():
        z=b[key]
        assert x['tokens']==z['tokens'][:96] and x['capped']
        ids=set(re.findall(r'\[(\d+)\]',z['text']))
        diff=ids-{v['q'] for v in bank[z['idx']]['history']}
        result.append(dict(idx=z['idx'],q=z['q'],u=z['u'],arm=z['arm'],transition=x['tag']+'-'+z['tag'],first=x['tag'],
                       final=z['tag'],extra_error=z['error']*(1-x['error']),clean_then_wrong=z['error']*x['ok'],
                       new_progress=z['ok']*(1-x['ok']),first_error=x['error'],error=z['error'],ended=z['ended'],
                       self_ref=z['q'] in diff,unknown_ref=sorted(diff-{z['q']}),math=z['why']))
    for arm in 'PNM':
        s=[v for v in result if v['arm']==arm]
        sums={k:sum(v[k] for v in s) for k in ['first_error','error','extra_error','clean_then_wrong','new_progress','ended']}
        table[arm]=dict(**sums,unknown=sum(bool(r['unknown_ref']) for r in s),changes=Counter(v['transition'] for v in s))
        print(arm,sums)
    lines(out/'samples.jsonl',result);write(out/'counts.json',table)
