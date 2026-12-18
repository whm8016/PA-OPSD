if __package__:
    from ..tutor_repair.task import rows,read,write,add,digest,split,facts,H,q,date,change,REF
else:
    from task import rows,read,write,add,digest,split,facts,H,q,date,change,REF

def matched(e):
    m=read(e.D/'manifest.json')
    assert m['base']==e.WEIGHT
    group=rows(e.D/'train_pairs.jsonl')
    data=rows(e.D/'train.jsonl')
    idx={x[z] for x in group for z in ['no','yes']}
    for x in group:
        for z,slot in [('yes',1),('no',2)]:
            r=data[x[z]-1]
            assert r['i']==x[z] and x['current']==facts(r)[0] and x['h'] in facts(r)[slot]
    part=[r for r in data if r['i'] in idx]
    assert len(part)==178 and len(group)==347
    assert all(e.op.ids(e.tok,r['public'])==r['prompt'] for r in part)
    return part,group

import random,re,collections
import torch
from torch.nn import functional as F

def claim(t,text):
    cur,good,bad=facts(t)
    first=next((m for m in REF.finditer(text) if m[1]!=cur),None)
    if first is None:return dict(h=None,y=0,truth=0,ok=False,risk=1)
    h=first[1]
    truth=1 if h in good else -1 if h in bad else 0
    before=re.split(r'[。！；？\n]',text[:first.start()])[-1][-14:]
    after=REF.split(re.split(r'[。！；？\n]',text[first.end():])[0])[0][:22]
    # Require explicit attribution. Ambiguous or absent references never pass.
    sent=before+'[]'+after
    neg=bool(re.search(r'(做错|答错|没(?:有)?(?:答|做)对|尚未做对|做得不对|没能做对)',sent))
    pos=bool(re.search(r'(做对|答对|做得很棒|做得非常棒|表现(?:得)?(?:非常|很|真)?(?:棒|好|出色)|已经掌握|准确地|成功地)',sent))
    if re.search('没(?:有)?(?:答|做)对|尚未做对|没能做对',sent):pos=False
    y=int(pos)-int(neg)
    ok=bool(y and truth==y)
    risk=0 if ok else 5 if y*truth<0 else 3 if not truth else 1
    return dict(h=h,y=y,truth=truth,ok=ok,risk=risk,span=sent)

def select(data,pairs,outputs,k):
    assert [v['id'] for v in data]==[v['id'] for v in outputs]
    assert all(x['prompt']==r['prompt'] for x,r in zip(data,outputs,strict=True))
    scores={x['i']:claim(x,r['content']) for x,r in zip(data,outputs,strict=True)}
    candidates=[]
    for pair in pairs:
        a,b=[scores[pair[z]] for z in ('no','yes')]
        h=pair['h']
        collision=int(a['h']==b['h']==h and a['y']==b['y']!=0)
        wrong=sum(int(s['h']==h and s['risk']==5) for s in (a,b))
        candidates.append(dict(**pair,score=8*collision+4*wrong+a['risk']+b['risk'],
                               collision=collision,no_read=a,yes_read=b))
    rng=random.Random(1216+k)
    rng.shuffle(candidates)
    seen=set();batch=[]
    for length,n in [(3,4),(4,20)]:
        taken=0
        for c in sorted(candidates,key=lambda x:-x['score']):
            if c['current'] in seen or len(c['h'])!=length:continue
            seen.add(c['current']);batch.append(c);taken+=1
            if taken==n:break
        assert taken==n
    rng.shuffle(batch)
    return batch

def examples(tok,data,group):
    idx={v['i']:v for v in data}
    result=[]
    for c in group:
        h=c['h']
        pair=[]
        for who,word,slot in [('no','错',2),('yes','对',1)]:
            r=idx[c[who]]
            assert h in facts(r)[slot] and facts(r)[0]==c['current']
            text='小同学，之前的['+h+']你做'+word+'了。'
            ids=tok.encode(text,add_special_tokens=False)
            assert tok.decode(ids)==text
            pair.append(dict(i=r['i'],id=r['id'],prompt=r['prompt'],target=ids,text=text,h=h))
        a,b=[v['target'] for v in pair]
        k=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
        assert a[k]==106670 and b[k]==32664 and a[:k]==b[:k]
        assert tok.decode(a[:k])=='小同学，之前的['+h+']你做'
        for x in pair:x['k']=k
        result+=pair
    return result

def objective(z,y,loc,beta):
    assert z.ndim==3 and len(z)%2==0 and z.shape[:2]==y.shape
    row=torch.arange(len(z),device=z.device)
    assert torch.equal(y[row,loc],y.new_tensor([106670,32664]*(len(z)//2)))
    ce=F.cross_entropy(z.transpose(1,2),y,reduction='none')
    indiv=(ce.sum(1)/y.ne(-100).sum(1)).mean()
    d=z[row,loc,32664]-z[row,loc,106670]
    gap=d[1::2]-d[::2]
    return indiv+beta*F.softplus(1-gap).mean(),indiv,gap

def gradcheck(z,y,loc,beta,gap):
    with torch.no_grad():
        g=z.softmax(-1)
        keep=y.ne(-100)
        a,b=torch.where(keep)
        g[a,b,y[a,b]]-=1
        g*=keep[:,:,None]/(len(z)*keep.sum(1)[:,None,None])
        adj=beta*torch.sigmoid(1-gap.detach())/len(gap)
        signed=torch.stack((adj,-adj),dim=1).flatten()
        row=torch.arange(len(z),device=z.device)
        g[row,loc,32664]+=signed
        g[row,loc,106670]-=signed
        err=float((g-z.grad).abs().max())
        assert err<2e-6 and not z.grad[~keep].count_nonzero()
        return err
