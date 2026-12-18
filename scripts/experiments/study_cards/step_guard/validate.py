"""Nested cross-validation and a grouped random-sign test, without opening deployment data."""
from .learn import *
def newton_projected(x,lam):
    x=x.reshape(-1,x.shape[-1])
    w=np.zeros(x.shape[1])
    for i in range(20):
        v,g=objective(w,x,lam)
        if np.linalg.norm(g)<1e-11:break
        p=expit(x@w)
        h=x.T@((p*(1-p))[:,None]*x)/len(x)+np.eye(len(w))*lam
        step=np.linalg.solve(h,g)
        f=1.
        while objective(w-f*step,x,lam)[0]>v-1e-4*f*(step@g)+1e-14:
            f*=.5
            assert f>1e-10
        w-=f*step
    assert np.linalg.norm(objective(w,x,lam)[1])<1e-10
    return w,None

def predict(dx,dr,masks):
    table={}
    assert (np.stack(masks).sum(axis=0)==1).all()
    for lam in GRID:
        z=np.zeros_like(dr);m=np.zeros_like(dr)
        for test in masks:
            w,_=(newton_projected if dx.shape[-1]==86 else fit)(dx[~test],lam)
            z[test]=(dx[test]@w)/scale(dx[~test]@w)
            m[test]=dr[test]/scale(dr[~test])
        for alpha in ALPHA:
            val=alpha*z+(1-alpha)*m
            table[lam,alpha]=(np.logaddexp(0.,-val).mean(),val)
    key=min(table,key=lambda k:(table[k][0],-k[0],k[1]))
    return key,table[key]

def run(out,pilot):
    out.mkdir()
    src=BASE/'encode01/train'
    z,h,r,_=features(src)
    dx=differences(h);dr=differences(r)
    qs=np.array([v['q'] for v in z[::3]])
    outer=folds(qs)
    oof=np.zeros_like(dr);choices=[]
    for test in outer:
        train=qs[~test]
        m=[np.isin(train,part) for part in np.array_split(np.random.default_rng(1216).permutation(sorted(set(train))),4)]
        (lam,alpha),_=predict(dx[~test],dr[~test],m)
        w,proof=fit(dx[~test],lam)
        oof[test]=alpha*(dx[test]@w)/scale(dx[~test]@w)+(1-alpha)*dr[test]/scale(dr[~test])
        choices.append(dict(reg=lam,alpha=alpha,held_out=qs[test].tolist(),fit=proof))
    lock=verify(BASE/'fit01')
    assert lock['code']==sha(Path(__file__).with_name('learn.py'))
    grid=load(BASE/'fit01/real/report.json')['best']
    k,(obs,raw)=predict(dx,dr,outer)
    assert k==(grid['reg'],grid['alpha']) and np.isclose(grid['loss'],obs,atol=1e-12,rtol=0.)
    assert np.array_equal(raw,np.load(BASE/'fit01/real/model.npz')['mix_oof'])
    save(out/'nested.json',dict(folds=choices,differences=oof.tolist()))
    print('nested',rate(oof),rate(dr),flush=True)
    if not pilot:assert verify(BASE/'validate_short02')['code']==sha(Path(__file__))
    # Work in an orthonormal basis of the training differences to accelerate repeated fits.
    mat=dx.reshape(86,-1)
    _,u=np.linalg.qr(mat.T,mode='reduced')
    small=u.T.reshape(43,2,86)
    assert np.allclose(mat@mat.T,u.T@u,atol=1.e-12,rtol=0)
    assert abs(predict(small,dr,outer)[1][0]-obs)<1.e-6
    rand=np.random.default_rng(1216)
    draws=[]
    with (out/'permutations.jsonl').open('x',encoding='utf8') as f:
        for i in range(40 if pilot else 999):
            s=rand.choice([-1.,1.],43)[:,None]
            key,(loss,pred)=predict(small*s[:,:,None],dr*s,outer)
            if i<4:
                ref,sc=predict(dx*s[:,:,None],dr*s,outer)
                assert key==ref and abs(loss-sc[0])<1e-6
            draws.append(float(loss))
            print(json.dumps(dict(i=i,key=key,sign=s[:,0].astype(int).tolist(),loss=float(loss))),file=f,flush=True)
            if i%100==0:print('draw',i,flush=True)
    lengths=-np.asarray([len(x) for z in read(REV/'train.jsonl') for x in z['texts']])
    res=dict(nested=rate(oof),original=rate(oof[:,0]),wording=rate(oof[:,1]),minimum=rate(dr),short=rate(differences(lengths)),
             loss=float(obs),B=len(draws),p=float((1+sum(x<=obs for x in draws))/(1+len(draws))),plan=sha(BASE/'来源对照.md'))
    print(res,flush=True)
    save(out/'results.json',res)
    save(out/'done.json',dict(code=sha(Path(__file__)),features=sha(src/'done.json'),fit=sha(BASE/'fit01/done.json'),
         hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    assert sys.argv[1] in ['short','full']
    run(BASE/sys.argv[2],sys.argv[1]=='short')
