from torch.nn import functional as F
import torch
def classify(t,pred):
    # Exact evidence of replay only; nonmatching output is unclassified.
    hits=[]
    y=pred['tokens']
    for c in t['traces']:
        seq=c['prefix']+c['step']
        if y[:len(seq)]==seq:hits.append(c['j'])
    if hits:
        assert len(hits)==1
        return 'known_good' if t['traces'][0]['j']==hits[0] else 'known_bad'
    return 'other'
def priorities(current,old):
    # Respond to an actual drop, maintain a nonzero floor on prior successes.
    raw={}
    for i,state in current.items():
        relapse=old.get(i)=='known_good' and state!='known_good'
        raw[i]=dict(known_good=.5,other=1.,known_bad=2.)[state]+float(relapse)
    return {i:w*len(raw)/sum(raw.values()) for i,w in raw.items()}
def objective(z,y,mode):
    assert z.shape[:2]==y.shape and len(y)==3
    valid=y.ne(-100)
    assert valid.any(1).all()
    nll=F.cross_entropy(z.transpose(1,2),y,reduction='none').sum(1)/valid.sum(1)
    active=float(mode!='ce')
    diff=nll[0]-nll[1:]
    total=nll[0]+active*.5*F.softplus(diff).mean()
    with torch.no_grad():
        w=active*.25*diff.sigmoid()
        factor=torch.cat([(1+w.sum()).reshape(1),-w])
        expected=z.softmax(-1)
        a,j=torch.where(valid)
        expected[a,j,y[a,j]]-=1
        expected*=valid[:,:,None]*(factor/valid.sum(1))[:,None,None]
    return total,nll.detach(),expected
