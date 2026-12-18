"""Learning the advantage of replacing a real reply. No dev judgments are read."""
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax,ndtr
from scipy.linalg import cho_solve,cho_factor
import sys,re,json,hashlib
from ..tutor_handoff.pack import rows,digest,load,dump,write,ROOT,salt
from ..tutor_patch.clean import screened
from ..tutor_handoff.model import outcome
from ..tutor_signal.score import V
from ..study_cards.lesson_rank.pack import NAMES,extract

LABEL=Path('data/pa_opsd/tutor_switch_20261216/train_review.txt')
SG=ROOT/'step_guard_20261216_r1'
PACK=ROOT/'lesson_rank_20261216_r1/pack01'
SEEDS=[1216,42,314,2718,2026]
ACQ=['adaptive','frozen','geometry','variance','random','short_train','reverse']
def solve(K,selected,y,prior):
    idx=np.asarray(selected)
    ch=cho_factor(K[np.ix_(idx,idx)]+.25*np.eye(len(idx)))
    map_=cho_solve(ch,K[idx])
    alpha=cho_solve(ch,y-prior[idx])
    mean=prior+K[:,idx]@alpha
    cov=K-K[:,idx]@map_
    assert np.min(cov.diagonal())>=-1e-10 and np.allclose(cov,cov.T)
    return mean,cov,alpha

def knowledge(mean,cov,allowed):
    # row a = proposed new rating, col b = decision on another prompt
    spread=np.abs(cov)/np.sqrt(.25+np.diag(cov))[:,None]
    scale=np.maximum(spread,1e-15)
    value=np.abs(mean[None,:])
    z=value/scale
    gain=spread*np.exp(-.5*z*z)/np.sqrt(2*np.pi)-value*ndtr(-z)
    assert gain.min()>-1e-12 and allowed.dtype==bool
    count=allowed.sum(1)
    return (gain*allowed).sum(1)/np.maximum(1,count)

def select(available,priority,n):
    taken=set();out=[]
    for j in sorted(available,key=lambda j:-priority[j]):
        if j//2 not in taken:
            taken.add(j//2);out.append(j)
            if len(out)==n:break
    assert len(out)==n
    return out

def quality(public,text):
    head,s=public.split('\n学情记录\n')
    current=head.splitlines()[1][1:-1];stamp=head.split('\n时间: ')[1].splitlines()[0]
    info=json.loads(s.splitlines()[0])['可引用历史']
    seen=set();correct=set();wrong=set()
    for note in info:
        assert note.split('\n时间: ')[1].splitlines()[0]<stamp
        q=note.splitlines()[0][1:-1]
        seen.add(q)
        if note.endswith('结果: 正确'):correct.add(q)
        else:
            assert note.endswith('结果: 错误')
            wrong.add(q)
    ids=set(re.findall(r'\[(\d+)\]',text))-{current}
    return dict(ok=int(bool(ids) and ids<=correct-wrong),outside=int(bool(ids-seen)),no_id=int(not ids),conflict=int(bool(ids&correct&wrong)),ids=sorted(ids))

def pick(values,allowed,penalty=None):
    if not allowed:return 0
    val=values if penalty is None else values-penalty
    return max(allowed,key=lambda i:(val[i],-i))

def canonical(group):
    first={}
    return np.array([first.setdefault(t['text'],j) for j,t in enumerate(group)])

def vec(h,r):
    n=np.linalg.norm(h,axis=1,keepdims=True)
    assert np.isfinite(h).all() and (n>0).all()
    return softmax(-r)@(h/n),float(expit(r.min())),float(r[-1])

def extract_all(src):
    manifest=load(src/'done.json')
    assert all(digest(src/f)==v for f,v in manifest['hashes'].items())
    H=np.load(src/'vectors.npy').astype(float)
    cursor=0;out={}
    for r in rows(src/'rows.jsonl'):
        logit=np.array(r['scores'] if 'scores' in r else r['logits'])
        n=len(logit);ids=r.get('ids',r.get('tokens'))
        assert r['indices'][-1]==len(ids)-1 and all(ids[i]==198 for i in r['indices'])
        key=(r['question'],tuple(r['steps'])) if 'question' in r else r['i']
        assert key not in out
        out[key]=vec(H[cursor:cursor+n],logit)
        cursor+=n
    assert len(H)==cursor
    return out

def key(x):
    return x['public'].split('\n知识点:')[0].split('\n',2)[2],tuple(t for t in x['text'].splitlines() if t.strip()) or ('',)

def labels(root):
    path=root/'input01'
    tr=screened(V/'pack02','train')
    base=np.array([outcome(r,len(r['ends']))['ok'] for r in tr],dtype=float)
    h,*lines=LABEL.read_text('utf8').splitlines()
    assert h=='# '+digest(path/'blind.jsonl')
    mapping=rows(path/'key.jsonl')
    assert len(lines)==len(mapping)==154
    mark=np.full(154,-1)
    for line,m in zip(lines,mapping,strict=True):
        k,tag,why=line.split(' ',2)
        assert tag in ('E','P','U','ED','PD','UD') and int(k)==m['idx'] and why
        slot=m['i']*2+int(m['arm'])-1
        assert mark[slot]<0
        mark[slot]=int(tag=='P')
    assert mark.min()>=0
    return base,mark,mark-np.repeat(base,2)

def audit(X,sel,prior,y,alpha):
    x=X[sel];w=x.T@alpha;target=y-prior[sel]
    def fn(v):
        r=x@v-target
        return float((r@r+.25*(v@v))/2),x.T@r+.25*v
    zero=np.zeros_like(w);before,g=fn(zero)
    norm=np.linalg.norm(g);eps=g/norm*1e-5
    numeric=(fn(eps)[0]-fn(-eps)[0])/2e-5
    after,grad=fn(w)
    assert abs(norm-numeric)<1e-6 and after<before and np.linalg.norm(grad)<1e-8
    return dict(initial=before,final=after,gradient=float(norm),finite=float(numeric),weight=float(np.linalg.norm(w)),grad_end=float(np.linalg.norm(grad)))

def features(data,enc):
    V,r,t=zip(*(enc[key(x)] for x in data))
    return np.vstack(V),np.array(r),np.array(t)

def fit(root,small,out):
    assert all(digest(Path(f))==h for f,h in load(root/'input01/lock.json').items())
    enc=extract_all(root/('probe01' if small else 'encode01'))
    d=rows(root/'input01/train.jsonl')
    base,mark,y=labels(root)
    n=2 if small else 77
    d=d[:3*n];y=y[:2*n]
    for b,x in enumerate(d):
        assert x['i']==b//3 and int(x['arm'])==b%3
    v,r,_=features(d,enc)
    ix=np.arange(3*len(y)//2).reshape(-1,3)
    initial=ix[:,0].repeat(2);alt=ix[:,1:].flatten()
    raw=v[alt]-v[initial]
    rms=float(np.sqrt(np.mean((raw*raw).sum(1))))
    X=.5*raw/rms
    K=X@X.T
    prior=r[alt]-r[initial]
    stem=np.array([d[i]['stem'] for i in alt])
    assert np.all(stem[::2]==stem[1::2])
    diff=stem[:,None]!=stem[None,:]
    assert not np.any(diff[::2,1::2].diagonal())
    length=np.array([len(d[i]['text']) for i in alt])
    models={};logs=[];orders=[]
    def update(key,sel,add,round_,rank):
        observed=y[sel].copy()
        mean,cov,coef=solve(K,sel,observed,prior)
        result=audit(X,sel,prior,observed,coef)
        log=dict(key=key,round=round_,new=add,selected=sel.copy(),targets=observed.tolist(),check=result,
                 priority=None if rank is None else rank.tolist())
        logs.append(log)
        models[key]=dict(w=X[sel].T@coef,x=X[sel],rms=rms)
        return mean,cov
    if small:
        update('smoke',[0,2],[0,2],1,None)
    else:
        for seed in SEEDS:
            order=np.random.default_rng(seed).permutation(len(y)).tolist()
            random=np.empty(len(y));random[order]=-np.arange(len(y))
            for mode in ACQ:
                sel=[];frozen=None
                for epoch in range(3):
                    remain=[j for j in order if j//2 not in {k//2 for k in sel}]
                    if epoch==0:rank=random
                    else:
                        mask=diff&np.isin(np.arange(len(y)),remain)[None,:]
                        kg=knowledge(mean,cov,mask)
                        if epoch==1:fixed=kg.copy();m0=mean.copy()
                        rank={'adaptive':kg,'frozen':fixed,'geometry':knowledge(m0,cov,mask),
                            'variance':np.diag(cov),'short_train':-length,'reverse':-kg,'random':random}[mode]
                    add=select(remain,rank,12);sel+=add
                    name=f'{mode}_{seed}_{epoch+1}'
                    mean,cov=update(name,sel,add,epoch+1,rank)
                    if mode in ('frozen','geometry') and epoch<2:
                        assert np.array_equal(models[name]['w'],models[f'adaptive_{seed}_{epoch+1}']['w'])
            orders.append(order)
        update('full',list(range(len(y))),list(range(len(y))),1,None)
    write(out/'fits.jsonl',logs)
    dump(out/'train.json',dict(rms=rms,n=n,base=base.tolist(),pairs=mark.tolist(),orders=orders,step_prior=prior.tolist()))
    np.savez_compressed(out/'models.npz',**{k:m['w'] for k,m in models.items()})
    print('fitted',len(logs),logs[0]['check'],flush=True)
    return models,enc

def policy(group,enc,models,skip):
    V,r,last=features(group,enc)
    first=canonical(group)
    flags=[quality(x['public'],x['text']) for x in group]
    eligible=[i for i,f in enumerate(flags) if f['ok']]
    if skip:eligible=[0]
    candidates=np.arange(len(group)).tolist() if not skip else [0]
    lengths=-np.array([len(x['text']) for x in group])
    choose=dict(parent=0,short=pick(lengths,eligible),prm=pick(r,eligible),last=pick(last,eligible),
                first=pick(np.zeros(len(group)),eligible),short_open=pick(lengths,candidates),prm_open=pick(r,candidates))
    margins={}
    for name,m in models.items():
        u=.5*(V-V[0])/m['rms']
        z=(r-r[0]+u@m['w'])[first]
        assert abs(z[0])<1e-9
        margins[name]=z.tolist()
        choose[name]=pick(z,eligible)
        if name.startswith(('adaptive_','frozen_')) or name=='full':
            x=m['x'];B=u@x.T
            var=np.maximum(0.,(u*u).sum(1)-(B*cho_solve(cho_factor(x@x.T+.25*np.eye(len(x))),B.T).T).sum(1))
            choose['cautious_'+name]=pick(z,eligible,np.sqrt(var[first]))
            choose['open_'+name]=pick(z,candidates)
    return dict(i=group[0]['i'],id=group[0]['id'],q=group[0]['q'],arms=[x['arm'] for x in group],
        hash=[hashlib.sha256(x['text'].encode()).hexdigest() for x in group],flags=flags,eligible=eligible,skip=skip,choice=choose,
        lengths=(-lengths).tolist(),prm=r.tolist(),gains=margins)

def run(out,small):
    out.mkdir();root=out.parent
    if not small:assert load(root/'short02/done.json')['entry']==digest(Path(__file__))
    models,enc=fit(root,small,out)
    path=root/'input01'
    if small:
        a=rows(path/'train.jsonl')[:3]
        rec=policy(a,enc,models,False)
        dump(out/'probe.json',rec)
    else:
        dev=rows(path/'dev.jsonl')
        seven=[policy(dev[i:i+7],enc,models,False) for i in range(0,len(dev),7)]
        assert all(x['arms'][0]=='base' for x in seven) and len(seven)==86
        write(out/'seven.jsonl',seven)
        ext=SG/'encode01/dev'
        extra=extract_all(ext)
        six=[];panel=rows(PACK/'public.jsonl')
        assert digest(PACK/'public.jsonl')==load(PACK/'manifest.json')['dev']
        for i,r in enumerate(rows(ext/'input.jsonl')):
            x=panel[r['j']]
            assert r['id']==x['id'] and r['i']==i%6 and r['j']==i//6
            t=x['texts'][i%6]
            assert r['digest']==hashlib.sha256(t.encode()).hexdigest()
            k=(r['question'],tuple(r['steps']));u=extra[243+i]
            if k in enc:assert np.allclose(u[0],enc[k][0],atol=1e-7)
            enc[k]=u
        for j,x in enumerate(panel,1):
            q=extract(x['public'])[0];pub=x['public'][1]['content']
            g=[dict(text=t,q=q,arm=a,i=j,id=x['id'],public=pub) for t,a in zip(x['texts'],NAMES,strict=True)]
            six.append(policy(g,enc,models,'image_' in pub.split('\n知识点:')[0]))
        assert sum(not t['skip'] for t in six)==86
        write(out/'six.jsonl',six)
    dump(out/'done.json',dict(small=small,entry=digest(Path(__file__)),plan=digest(root/'训练约定.md'),labels=digest(LABEL),
        upstream=digest(root/('probe01' if small else 'encode01')/'done.json'),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ('small','full')
    run(Path(sys.argv[1]),sys.argv[2]=='small')
