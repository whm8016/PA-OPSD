"""How much mathematical evidence is new with respect to complete paths? No training or model selection."""
from common import *
from precise import Precise
from collections import Counter
from structure_edges import bank
from lookup import compare
def run(out,src='struct_edges01'):
    root=source(src);p=Precise(labels=False)
    cat=read(root/'summary.json')['cat']
    table=bank(cat)
    sign(out,[source(cat)/'items.jsonl',root/'status.json',p.lock/'events.jsonl',p.lock/'people.jsonl',p.lock/'bank.jsonl'])
    with np.load(root/'static.npz') as z:new=z['new'];cl=z['cluster']
    sets={'train':p.A&(p.u<=420),'stage':p.A&(p.u>420)&(p.u<=560),'dev':p.A&(p.u>560),'current':p.current}
    measures=('operation','same_role','same_condition_role','transfer','strict_transfer')
    summary={};data={}
    for k in measures:
        with np.load(root/f'{k}.npz') as z:r=z['r'];h=z['c']
        assert (cl[r]!=cl[h]).all() and (p.cluster[r]!=p.cluster[h]).all()
        unique,back=np.unique(p.q[r].astype(np.int64)*10000+p.q[h],return_inverse=True)
        match=[]
        for j in unique:
            a,b=divmod(j,10000)
            rel=compare(table[a],table[b])
            assert k in rel
            match.append(('full_path' in rel,'subject_path' in rel,p.bank[a]['last']==p.bank[b]['last']))
        flag=np.array(match,dtype=bool)[back]
        counts=np.bincount(r,minlength=p.N)
        data[k+'_n']=counts
        summary[k]={}
        for m,tag in enumerate(('full','subject','last')):
            c=np.bincount(r[flag[:,m]],minlength=p.N)
            data[k+'_'+tag]=c
            for sp,take in sets.items():
                for typ,mask in [('all',take),('first_cluster',take&new)]:
                    ok=mask&(counts>0);fresh=ok&(counts>c)
                    summary[k].setdefault(sp+'_'+typ,{})[tag]=dict(n=ok.sum(),people=len(set(p.u[ok])),edges=counts[ok].sum(),
                       edges_new=(counts[ok]-c[ok]).sum(),any_new=fresh.sum(),new_people=len(set(p.u[fresh])),only_new=(ok&(c==0)).sum(),
                       all_already=(ok&(counts==c)).sum(),mixed=(fresh&(c>0)).sum())
                    info=summary[k][sp+'_'+typ][tag]
                    assert info['any_new']==info['only_new']+info['mixed'] and info['n']==info['any_new']+info['all_already']
    lines(out/'samples.jsonl',(dict(i=i,first_cluster=new[i],**{k:v[i] for k,v in data.items()}) for i in p.i[p.A|p.current]))
    np.savez_compressed(out/'counts.npz',i=p.i,first_cluster=new,**data)
    save(out/'summary.json',summary)
    for k in measures:print(k,summary[k]['dev_first_cluster']['full'])
