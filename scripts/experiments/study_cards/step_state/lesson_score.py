"""Validate rules only on disjoint training learners. Keep real student prefixes and all errors."""
from collections import defaultdict
import numpy as np
from .io import read,write,sha,rows,lines,use
from .experience import evidence,where
from .coach import annotated
from .read_tree import validated,tree,logprob,encoded,prefix,order,PATHS,NODES,greedy
from . import SEED

def expectation(T,S,y):
    y=np.asarray(y,dtype=int)
    assert y.shape==(3,)
    w=np.exp(logprob(S))
    ce=-T[NODES,y[None,:]]
    p,q=np.exp(S[NODES]),np.exp(T[NODES])
    delta=np.eye(3)[y]
    kl=np.sum(q*(T[NODES]-S[NODES]),-1)
    conf=(((p-q)*(p-delta)).sum(-1)<0).astype(float)
    a=int(y[0]);b=int(y[1]);c=int(y[2])
    ideal=-T[prefix(y),y]
    change=[]
    for pos,true in enumerate((a,b)):
        v=1 if pos==0 else 4+a*3
        labels=-T[v:v+3,y[pos+1]]
        change.append(float(np.mean(np.delete(labels,true))-labels[true]))
    return dict(wrong_initial_cost=change[0],wrong_link_cost=change[1],
         ideal=ideal.tolist(),expected=(w@ce).tolist(),kl=(w@kl).tolist(),conflict=(w@conf).tolist())

def sample_rows(group,old,model,rev,cues):
    code=order(old['code'],rev);gold=np.array(encoded(code))
    user=group[model][old['i'],rev,'public']
    direct=user['greedy']
    student=encoded(direct);nodes=prefix(student)
    target=lambda key:group['teacher'][old['i'],rev,key]
    terms={}
    for label in ['plain']+[k+'_'+p for k in cues for p in ('note','blank')]:
        t=target(label)
        greedy=encoded(t['greedy'])
        z=t['log'][nodes]
        terms[label]=dict(greedy=greedy,teacher=z.argmax(-1).tolist(),nll=(-z[np.arange(3),gold]).tolist(),
                  exact=bool(np.all(greedy==gold)))
    return dict(i=old['i'],u=old['u'],cluster=old['cluster'],student=student,truth=gold.tolist(),model=model,
        order=rev,from_code=direct,metrics=terms,expect=expectation(target('plain')['log'],user['log'],gold))

def report(cue,cases,source):
    seen=set();totals=defaultdict(list)
    rows0=[]
    greedy={}
    for r in cases:
        x=source[r['i']];rev=r['order']
        applicable=where(x,cue)[::(-1 if rev else 1)]
        conflicts=evidence(x,cue,order(r['from_code'],rev))
        if conflicts:seen.add(x['u'])
        for j,on in enumerate(applicable,start=1):
            if not on:continue
            m=r['metrics']
            p,a,b=[m[t] for t in ('plain',cue+'_note',cue+'_blank')]
            vals=[o['nll'][j] for o in (p,a,b)]
            hit=[int(o['teacher'][j]==r['truth'][j]) for o in (p,a,b)]
            totals[r['u'],r['i']].append(vals+hit)
            rows0.append(dict(i=r['i'],u=r['u'],order=rev,pos=j,model=r['model'],nll=vals,hit=hit,cue=cue))
        if any(applicable):
            greedy[r['i'],rev]=[int(r['metrics'][key]['exact']) for key in ('plain',cue+'_note',cue+'_blank')]
    users=defaultdict(list)
    for (u,i),v in totals.items():users[u].append(np.array(v).mean(0))
    a=np.stack([np.mean(v,axis=0) for v in users.values()])
    vals=a.mean(0)
    nll=vals[:3]
    accept=len(users)>=3 and len(seen)>=2 and nll[1]<min(nll[0],nll[2])
    hits=np.array([r['hit'] for r in rows0])
    rng=np.random.default_rng(SEED)
    w=rng.multinomial(len(a),np.full(len(a),1./len(a)),size=4000)
    gap=a[:,1]-a[:,2]
    summ=dict(cue=cue,people=len(users),repeat_people=len(seen),cases=len(totals),actions=len(rows0),nll=nll.tolist(),
        hit=vals[3:].tolist(),pass_rule=bool(accept),improve_users=int((gap<0).sum()),
        gain=[int(((hits[:,1]==1)&(hits[:,j]==0)).sum()) for j in (0,2)],
        damage=[int(((hits[:,1]==0)&(hits[:,j]==1)).sum()) for j in (0,2)],
        greedy=np.sum(list(greedy.values()),axis=0).tolist(),n_greedy=len(greedy),
        gap_ci=np.quantile((w@gap)/len(a),[.025,.975]).tolist())
    return rows0,summ

def run(out,panel,folder):
    data,metrics,s=validated(folder)
    assert s['mode']=='validate' and not s['smoke'] and s['panel']==sha(use(panel,'samples.jsonl'))
    inp=read(use(panel,'checks.json'))
    old={x['i']:x for x in annotated(inp['source']) if x['part']=='validate'}
    lessons=read(use(inp['lesson'],'lessons.json'));cues=lessons['priority']
    assert set(data)=={'live_42','live_314','live_2026','teacher'} and len(old)==26
    cases=[sample_rows(data,x,k,rev,cues) for x in old.values() for k in data if k!='teacher' for rev in (0,1)]
    lines(out/'samples.jsonl',cases)
    report0={};used=[];strong=[]
    for cue in cues:
        detail,report0[cue]=report(cue,cases,old)
        lines(out/(cue+'_triggers.jsonl'),detail)
        a=report0[cue]
        if a['pass_rule']:used.append(cue)
        if a['repeat_people']>=2 and a['people']>=3:strong.append(cue)
        print(cue,a['people'],a['repeat_people'],a['nll'],a['greedy'],a['pass_rule'],flush=True)
    exp={}
    for k in cases[0]['expect']:
        v=np.stack([np.asarray(r['expect'][k]) for r in cases])
        exp[k]=np.mean(v,axis=0).tolist()
    fit=used[0] if used else None
    key=fit or (strong[0] if strong else None)
    outdata=dict(panel=panel,lesson=inp['lesson'],source=folder,priority=cues,accepted=used,replicated=strong,
          note=fit,guard=key,order=['plain','note','blank'],stats=report0,tree=exp,checks=metrics,api=0)
    write(out/'verified.json',outdata)
    print('selected',fit,key,exp)
