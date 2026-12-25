"""Verify original span likelihoods and separate true reversals from changes to/from ties."""
from .parts import *
def run(out,source):
    m=load(pin(source,root=NEW));assert m['checked'] and m['extension']=='parts'
    old=load(pin(source,'groups.json',NEW))
    g=rows(pin(source,'samples.jsonl',NEW));gpu=m['gpu']
    auth=load(pin(gpu,root=NEW));answers=NEW/gpu/'result/answers.jsonl'
    assert sha(answers)==auth['hashes']['result/answers.jsonl']
    raw={x['key']:x for x in rows(answers)}
    stat={x['key']:x for x in rows(pin(source,'evidence.jsonl',NEW))}
    assert set(raw)==set(stat)
    for t in g:
        for c in CONDITIONS:
            k=t[c]['key'];v=raw[k];ref=stat[k];idx=ref['gold']
            assert len(v['logp'][0])==len(v['logp'][1])==ref['nt']+1
            assert v['tokens'][0][-1]==v['tokens'][1][-1]==151645
            score=[np.sum(y[:-1]) for y in v['logp']]
            value=score[idx]-score[1-idx]
            assert abs(value-t[c]['margin'])<1e-7 and ref['margin']==t[c]['margin']
            assert (value==0)==(t[c]['margin']==0) and (value>0)==t[c]['correct']
    stats={};changes=[]
    for z,ok in [('all',None),('original_good',True),('original_wrong',False)]:
        sub=[t for t in g if ok==None or t['orig_good']==ok]
        v=dict(n=len(sub),correct={c:sum(t[c]['correct'] for t in sub) for c in CONDITIONS},
          pairs={a+'_to_'+b:{field:transitions(sub,a,b,field) for field in ['margin','immediate','with_eos']}
             for a,b in [('plain','structure'),('neutral','structure'),('plain','neutral')]})
        stats[z]=v
        assert v['correct']==old[z]['correct']
        for pair,methods in v['pairs'].items():
            a,b=pair.split('_to_')
            for field,summary in methods.items():
                before=old[z]['pairs'][pair][field]
                assert all(summary[k]==r for k,r in before.items() if k not in ('repair','harm'))
                assert len(sub)==sum(summary['transition'].values())
                assert sum(t[a][field]<0<t[b][field] for t in sub)==summary['repair']
                assert sum(t[a][field]>0>t[b][field] for t in sub)==summary['harm']
                for label in ('repair','harm'):
                    if summary[label]!=before[label]:
                        changes.append(dict(scope=z,pair=pair,field=field,name=label,old=before[label],revised=summary[label]))
    dump(out/'samples.jsonl',g);dump(out/'changes.jsonl',changes)
    write(out/'groups.json',stats)
    write(out/'verified.json',dict(source=source,n=len(g),split=m['split'],changes=len(changes),
          old_source=m['design']['parts'],code=sha(HERE/'parts.py'),api=0,updates=0))
    print(len(changes),'label changes, strict signs',stats['all']['pairs']['plain_to_structure']['margin'])
