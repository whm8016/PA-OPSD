"""Estimate a question-conditioned preference direction from 43 training edits only."""
from .freeze import *
from ..lesson_rank.pack import extract
from ..tutor_vector.encode import body,fields

def directions(u,t,delta):
    w=(u@t.T)**4
    assert np.all(w.sum(axis=1)>0)
    w/=w.sum(axis=1,keepdims=True)
    m=w@delta
    g=delta.mean(0)
    # One unit gradient step on 1/2 weighted squared error from a zero vector.
    post=np.stack([a@(x-delta) for x,a in zip(m,w,strict=True)])
    assert np.max(abs(post))<1e-12 and np.all(np.linalg.norm(m,axis=1)>0)
    idx=np.random.default_rng(42).permutation(len(t))
    return {'conditional':m,'global':np.tile(g,(len(u),1)),'shuffle':w[:,idx]@delta,'inverse':-m},w,post

def run(out,short):
    out.mkdir()
    inp=REV/'train.jsonl'
    assert sha(inp)=='26d6d42cef4000d3f68a2c682513184d9746c61d5b0b4eba05027eca22bea78f'
    cases=read(inp)
    if short:cases=cases[:4]
    else:assert check(BASE/'fitshort01')['n']==4
    assert len(cases)==len({r['q'] for r in cases})==(4 if short else 43)
    train=PACK/'train.jsonl'
    assert sha(train)==load(PACK/'manifest.json')['train']=='e63d34670b3309f46910af35bd7c8aeb2d4024d18b031154ee7ad68dc042680b'
    pool=read(train)
    people={r['id']:r['public'] for r in pool}
    tq={}
    for r in pool:
        qid=extract(r['public'])[0]
        q=body(fields(r['public'][1]['content'])[0])
        assert tq.setdefault(qid,q)==q
    assert len(tq)==112
    for z in cases:
        assert z['public']==people[z['id']] and z['q']==extract(z['public'])[0]
        assert z['texts'][0]==z['original'] and len(set(z['texts']))==3
    e=embed(sorted(set(tq.values())|{clean(s) for r in cases for s in r['texts'][1:]}),out)
    delta=np.stack([e[clean(r['texts'][1])]-e[clean(r['texts'][2])] for r in cases])
    t=np.stack([e[tq[r['q']]] for r in cases])
    assert np.all(np.linalg.norm(delta,axis=1)>1e-6)
    save(out/'train.json',dict(ids=[r['id'] for r in cases],q=[r['q'] for r in cases],questions=tq))
    np.savez(out/'model.npz',t=t,delta=delta)
    pub,plans=inputs()
    assert not set(tq)&set(plans)
    assert not {k.split('||')[0] for k in people}&{z['id'].split('||')[0] for z in pub}
    f=BASE/'freeze01'
    assert check(f)['n']==140
    assert load(f/'encoder.json')['files']==load(out/'encoder.json')['files']
    ve=dict(zip(load(f/'texts.json'),np.load(f/'x.npy'),strict=True))
    if short:pub=pub[:4]
    rows=list(map(prepare,pub))
    u=np.stack([ve[r['question']] for r in rows])
    model=np.load(out/'model.npz')
    direct,w,g=directions(u,model['t'],model['delta'])
    v=direct['conditional']
    gd=direct['global'][0]
    assert np.allclose(gd,delta.sum(0)/len(delta))
    save(out/'update.json',dict(max_gradient_after=float(abs(g).max()),
        initial_gradient_norm=np.linalg.norm(v,axis=1).tolist(),global_l2=float(np.linalg.norm(gd)),
        cosine_with_global=(unit(v)@unit(gd)).tolist(),effective_n=(1/(w*w).sum(1)).tolist(),
        objective_drop=(.5*(v*v).sum(1)).tolist()))
    results=[]
    for j,(r,z) in enumerate(zip(rows,pub,strict=True)):
        x=np.stack([ve[s] for s in r['texts']])
        vals={k:x@v[j] for k,v in direct.items()}
        select=lambda ix:{a:pick(s,z['texts'],ix) for a,s in vals.items()}
        results.append(dict(id=r['id'],qid=r['qid'],choice=select(range(6)),pair=select([2,3]),
            values={k:v.tolist() for k,v in vals.items()}))
    write(out/'choices.jsonl',results)
    lock(out,dict(n=len(cases),training=sha(inp),proposal=sha(BASE/'迁移约定.md'),analysis=sha(Path(__file__)),
                  public=sha(f/'lock.json')))
    print(len(cases),len(rows),'global norm',np.linalg.norm(gd),'max residual gradient',abs(g).max())

if __name__=='__main__':
    assert sys.argv[1] in ('short','full')
    run(BASE/sys.argv[2],sys.argv[1]=='short')
