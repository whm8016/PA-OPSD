"""Offline citation metrics after prediction freeze. Keep all records and abstentions."""
from .live_data import SRC,V,D
from .live_gpu import ROOT,read,dump,rows,sha,Path
from .live import fields,Harness
from .cardpool import lines
from ..diagnosis_probe.offline import summary
from collections import Counter
import numpy as np,sys,joblib

def score(out):
    pool=ROOT/'pool01'
    cases=rows(D/'analysis01/cases.jsonl')
    labels={x['id']:x for x in cases}
    dev={x['sample_id']:x['target']['diagnosis'] for x in rows(SRC/'dev_references.jsonl')}
    sup={x['id']:[a['record'] for a in x['selected']] for x in rows(V/'freeze03/audit.jsonl')}
    rec=joblib.load(pool/'features.joblib')
    outputs={}
    for n in (128,420):
        folder=ROOT/f'fit{n}a'
        assert sha(folder/'blind.jsonl')==read(folder/'status.json')['predictions']
        blind=rows(folder/'blind.jsonl')
        for split in ('train','dev'):
            selected=[a for a in blind if bool(a['fold'])==(split=='train')]
            assert len(selected)==(n if split=='train' else 140)
            agg={};evidence=[];stats=Counter()
            for b in selected:
                r=rec[b['i']]
                c=labels[b['id']]
                assert c['id']==r['id']
                y=set(c['prior'])
                assert y<={p['q'] for p in r['pool']}
                stats.update(n=1,people=bool(y),refs=len(y),one=len(y)==1)
                vals={}
                for k,js in b['options'].items():
                    val=agg.setdefault(k,Counter())
                    shown=[r['h'][j] for j in js]
                    q=[fields(t)['qid'] for t in shown]
                    val.update(offers=len(q),empty=not q,missing=not set(sup.get(r['id'],[]))<=set(shown))
                    if y:
                        val.update(first=bool(set(q[:1])&y),hit=len(set(q)&y),any=bool(set(q)&y),
                                   all=y<=set(q),exact=y==set(q),extras=len(set(q)-y))
                    vals[k]=q
                evidence.append(dict(i=c['i'],id=r['id'],current=r['now'],raw=c['raw'],prior=c['prior'],
                                     same=c['tied_only'],choices=vals,positions=b['options'],history=r['h'],trace=b['trace']))
            key=f'{split}{n}'
            lines(out/(key+'.jsonl'),evidence)
            outputs[key]=dict(stats=stats,metrics=agg)
            if split=='dev':
                outputs[key]['diagnosis']=summary(np.array([dev[b['id']] for b in selected]),[b['label'] for b in selected])
            print(key,stats,flush=True)
    dump(out/'scores.json',outputs)
    # Verify public execution for all 140 and equality on a new identifier.
    h=Harness(ROOT/'fit420a')
    cases=rows(pool/'dev.jsonl')
    ref=rows(ROOT/'fit420a/dev_retain.jsonl')
    for i,(row,expected) in enumerate(zip(cases,ref,strict=True)):
        a=h.predict(row,'retain')
        assert all(a[k]==v for k,v in expected.items())
        if i<5:
            fake=dict(row,sample_id='unseen',messages=row['messages']+[dict(role='assistant',content='wrong')],teacher_privileged='wrong')
            z=h.predict(fake,'retain')
            assert z==dict(a,id='unseen')
            cur=rec[420+i]['now']
            clean=rec[420+i]['h']
            alt=h.predict(dict(uid='new',question_info=cur,history_info=clean+[cur,cur]),'retain')
            assert alt['public']==a['public']
    dump(out/'verified.json',dict(n=140,unseen=5,forged=5,same_time=5,calls=0,scores=sha(out/'scores.json')))
if __name__=='__main__':score(Path(sys.argv[1]))
