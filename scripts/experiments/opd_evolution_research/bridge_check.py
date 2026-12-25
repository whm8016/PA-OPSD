"""Verify composite joins plus rejection of a bad key or time. No hidden state passed."""
from .common import *
from .state_bridge import query
from collections import Counter
def run(out,bridge):
    cfg=read(use(bridge,'info.json'));folder=cfg['deploy']
    src=read(use(folder,'info.json'))['source']
    inputs=rows(use(src,'public.jsonl'))
    states=rows(use(bridge,'states.jsonl'))
    results=[];tests=[]
    for x,z in zip(inputs,states,strict=True):
        args=[x['id'],x['q'],x['time'],'opening',cfg['version']]
        assert query(bridge,*args)==z
        selfids={r['i'] for r in z['evidence']}
        shown={q for c in z['history_card'] for q in c['events']}
        assert set(z['common_events'])==shown&selfids
        used=x['choice']['own']!=x['choice']['total']
        assert selfids or x['choice']['own']==x['choice']['total']==x['choice']['other']
        assert not used or selfids
        results.append(dict(idx=x['idx'],u=x['u'],q=x['q'],n=len(selfids),n_batch=len(z['related']),n_clusters=z['clusters'],
                  visible=len(shown&selfids),all_visible=bool(selfids) and selfids<=shown,changed=used,
                  count_correct=sum(a['observed'] for a in z['evidence']),both_outcomes=len({a['observed'] for a in z['evidence']})==2,
                  own=x['choice']['own'],total=x['choice']['total'],other=x['choice']['other']))
    for j in range(5):
        args=[x['id'],x['q'],x['time'],'opening',cfg['version']];args[j]+='_invalid'
        try:query(bridge,*args)
        except (ValueError,AssertionError):tests.append(j)
        else:raise AssertionError(j)
    lines(out/'samples.jsonl',results)
    stats={k:dict(n=len(g),any_visible=sum(r['visible']>0 for r in g),fully_visible=sum(r['all_visible'] for r in g),
           transitions=Counter(r['total']+'-'+r['own'] for r in g),mixed=sum(r['both_outcomes'] for r in g),
           batch1=sum(r['n_batch']==1 for r in g),cluster1=sum(r['n_clusters']==1 for r in g)) for k,g in [
             ('any',results),('changed',[v for v in results if v['changed']])]}
    write(out/'verified.json',dict(bridge=bridge,tests=tests,stats=stats,api=0,steps=0));print(stats)
