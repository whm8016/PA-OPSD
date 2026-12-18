"""Freeze individual transfer and first-new-cluster flags before reading scores or fitting the new structure."""
from common import *
from panel import store_edges
from precise import Precise
from lookup import compare,ITEM_VERSION
from collections import Counter,defaultdict
CHANNEL=('operation','same_condition','same_role','same_condition_role','different_condition','different_role','transfer','strict_transfer')
def bank(cat):
    table={int(z['question_id']):z for z in rows(source(cat)/'items.jsonl')}
    assert all(z['version']==ITEM_VERSION for z in table.values())
    return table
def run(out,cat='catalogue02'):
    tab=bank(cat);p=Precise(labels=False)
    sign(out,[source(cat)/'items.jsonl',source(cat)/'skills.json',p.lock/'events.jsonl',p.lock/'A.jsonl',p.lock/'people.jsonl',DOC/'迁移与换队列约定.md'])
    cluster=np.array([tab[q]['cluster'] for q in p.q])
    avail=np.array([bool(tab[q]['math']) for q in p.q])
    current=np.zeros(p.N,bool)
    groups=defaultdict(list)
    for g in p.groups:
        first={};prior=[]
        for i in g:
            current[i]=first.setdefault(cluster[i],p.t[i])==p.t[i]
            if not avail[i]:continue
            for j in prior:
                if p.t[j]>=p.t[i] or cluster[i]==cluster[j]:continue
                for field in compare(tab[p.q[i]],tab[p.q[j]]):
                    if field in CHANNEL:groups[field].append((i,j))
            if p.observed[i]:prior.append(i)
    def it():
        for f in CHANNEL:
            a=np.array(groups[f],np.int32)
            r,h=a[:,0],a[:,1]
            assert np.all(p.t[h]<p.t[r]) and np.all(p.u[r]==p.u[h]) and np.all(cluster[r]!=cluster[h])
            yield f,r,h
    masks,stats=store_edges(out,p,it())
    data=np.stack([masks[c] for c in CHANNEL],axis=1)
    assert np.array_equal(data[:,0,0],data[:,1,0]+data[:,4,0])
    assert np.all(data[:,7,0]<=data[:,6,0]) and np.all(data[:,6,0]<=data[:,2,0])
    np.savez_compressed(out/'static.npz',counts=data,new=current,coded=avail,cluster=cluster)
    sp={'train':p.u<=420,'stage':(p.u>420)&(p.u<=560),'dev':p.u>560,'handoff':p.current}
    tbl={}
    for k,m in sp.items():
        take=m&(p.A if k!='handoff' else p.current)
        sub={}
        for h,sel in {'all':p.active,'new':current,'new_coded':current&avail,**{w:current&(data[:,j,0]>0) for j,w in enumerate(CHANNEL)}}.items():
            ok=sel&take;sub[h]=dict(rows=sum(map(int,ok)),people=len(set(p.u[ok])),clusters=len(set(cluster[ok])))
        tbl[k]=sub
    lines(out/'samples.jsonl',(dict(i=i,q=p.q[i],u=p.u[i],cluster=cluster[i],first_cluster=current[i],coded=avail[i],
           counts=dict(zip(CHANNEL,data[i,:,0]))) for i in p.i[p.A]))
    save(out/'summary.json',dict(stats=stats,table=tbl,channels=CHANNEL,cat=cat,labels_read=False))
    for k,g in tbl.items():print(k,[g[z]['rows'] for z in ('all','new_coded','operation','same_role','transfer','strict_transfer')])
