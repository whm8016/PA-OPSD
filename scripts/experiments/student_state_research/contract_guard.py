"""Probe the API for truncated, altered or misbound replays without disclosing raw records."""
from common import *
import importlib.util
def run(out,package='handoff02',mode='reproduce'):
    home=source(package)/'release'
    sign(out,[home/'manifest.json',home/'lookup.py'])
    spec=importlib.util.spec_from_file_location('query_api',home/'lookup.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    store=api.Store(home);results=[]
    for key in sorted(store.index)[::7]:
        state=store.get_state(*key)
        hist=[dict(sample_id=key[0],**{k:v[k] for k in ['q','t','i','pos','correct']}) for v in state['evidence']]
        assert store.replay(*key[:3],hist)==state
        for kind in ('missing_tail','switched_event','earlier_answer','switched_question','other_sample','future'):
            h=hist.copy();params=list(key[:3])
            if kind=='missing_tail':h=h[:-1]
            if kind=='switched_event':h[-1]=dict(h[-1],i=1000000+h[-1]['i'])
            if kind=='earlier_answer':h[-1]=dict(h[-1],correct=1-h[-1]['correct'])
            if kind=='switched_question':params[1]=str((int(params[1])+1)%7652)
            if kind=='other_sample':params[0]='unknown';h=[dict(x,sample_id='unknown') for x in h]
            if kind=='future':h+=[dict(sample_id=key[0],t=key[2]),dict(sample_id=key[0],t='2099-12-31T23:59:59')]
            try:
                new=store.replay(*params,h)
                accepted=True
                if kind=='future':assert new==state
            except api.StateError:accepted=False
            results.append(dict(case=kind,accepted=accepted))
    lines(out/'samples.jsonl',results)
    stats={k:sum(v['accepted'] for v in results if v['case']==k) for k in sorted({v['case'] for v in results})}
    save(out/'verified.json',stats);print(stats)
    assert stats['future']==100
    if mode=='reproduce':assert stats['missing_tail']==100
    else:assert sum(stats.values())==100
