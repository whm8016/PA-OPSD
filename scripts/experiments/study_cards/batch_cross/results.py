"""Paired effects and simultaneous change counts with resampling by current question."""
from .compare import *
import numpy as np

def effects(rows,field):
    signatures=Counter()
    by=defaultdict(list)
    for x in rows:
        u,t,v,s=(int(x[k][field]) for k in ARMS)
        signatures[''.join(map(str,[u,t,v,s]))]+=1
        stats=dict(u4=u,t4=t,u16=v,t16=s,common_parent=u*v,common_tuned=t*s,
            change4=t-u,change16=s-v,interaction=(s-v)-(t-u),stable_change=t*s-u*v,
            gain4=(1-u)*t,gain16=(1-v)*s,loss4=u*(1-t),loss16=v*(1-s),
            same_loss=u*v*(1-t)*(1-s),same_gain=(1-u)*(1-v)*t*s,
            stable_gain=(1-u*v)*t*s,stable_loss=u*v*(1-t*s),
            switch_parent=abs(u-v),switch_tuned=abs(t-s),flip=(t-u)*(s-v)==-1,
            switch_training4=abs(t-u),switch_training16=abs(s-v),
            retain_both=u*v*t*s)
        by[x['q']].append([1]+list(stats.values()))
    m=np.array([np.sum(entries,axis=0) for entries in by.values()])
    totals=m.sum(axis=0)
    assert totals[0]==len(rows)
    c=np.random.default_rng(1217).multinomial(len(by),np.full(len(by),1/len(by)),size=20000)
    v=c@m
    result=dict(n=len(rows),questions=len(by),profiles=signatures,totals={},ci={})
    for i,k in enumerate(stats,1):
        result['totals'][k]=int(totals[i])
        if k in ('change4','change16','interaction','stable_change'):
            result['ci'][k]=np.quantile(v[:,i]/v[:,0],[.025,.975]).tolist()
    return result

def run(out):
    out.mkdir()
    p=BASE/'compare01'
    checked(p)
    marks=read(BASE/'marks.json')
    assert marks['source']==digest(p/'blind.jsonl')
    allrows=rows(p/'paired.jsonl')
    n=0
    for x,y,z in zip(rows(p/'blind.jsonl'),rows(p/'links.jsonl'),marks['scores'],strict=True):
        n+=1
        assert n==x['key']==y['key']==z['key'] and z['code'] in ('P','E','D','U')
        assert x['sha']==y['sha']==hashlib.sha256(x['text'].encode()).hexdigest()
        r=allrows[y['number']-1]
        for a in y['arms']:
            v=r[a]
            assert v['code'] is None and x['text']==v['text']
            v.update(code=z['code'],note=z['note'],key=n)
    for x in allrows:
        for a in ARMS:
            v=x[a]
            assert (v['code'] in ('P','E','D','U'))==x['math']
            v.update(valid=v['code']=='P',joint=v['code']=='P' and v['safe'])
        add(out/'paired.jsonl',x)
    text=[x for x in allrows if x['math']]
    seen={x['id'] for x in rows(PIV/'overlap01/overlap.jsonl') if x['current'] or x['text']}
    assert len(text)==86 and len(seen)==5
    sets={'text':text,'unseen':[x for x in text if x['id'] not in seen],
          'old':[x for x in text if x['id'] in {z['id'] for z in rows(PIV.parent/'tutor_replay_20261216_r1/input01/dev.jsonl')}],
          'rest':[x for x in text if x['id'] not in {z['id'] for z in rows(PIV.parent/'tutor_replay_20261216_r1/input01/dev.jsonl')}]}
    report={'safe':effects(allrows,'safe'),'joint':effects(text,'joint')}
    for k,s in sets.items():report[k]=effects(s,'valid')
    report['labels']={a:Counter(x[a]['code'] for x in text) for a in ARMS}
    print(report['text'])
    write(out/'stats.json',report)
    write(out/'done.json',dict(source=digest(p/'done.json'),marks=digest(BASE/'marks.json'),entry=digest(__file__),api=0,
        hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
