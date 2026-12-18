"""Score preexisting controlled edits after deployment choices have been frozen."""
from .freeze import *

def score(out):
    f=BASE/'freeze01'
    assert check(f)['n']==140
    out.mkdir()
    pub,plans=inputs()
    ix={v['id']:i for i,v in enumerate(pub)}
    src=REV/'dev.jsonl'
    assert sha(src)=='97dea491a9f267ce633c4bec7e0e3eb1897f3d901b55a124780761350a346068'
    edits=read(src)
    assert len(edits)==len(set(r['id'] for r in edits))==38
    texts=sorted({clean(s) for r in edits for s in r['texts']})
    e=embed(texts,out)
    assert load(f/'encoder.json')['files']==load(out/'encoder.json')['files']
    orig=dict(zip(load(f/'texts.json'),np.load(f/'x.npy'),strict=True))
    outrows=[]
    lookup=list(plans)
    allp=np.stack([orig[plans[k]] for k in lookup])
    for z in edits:
        i=ix[z['id']]
        r=prepare(pub[i])
        k=z['q']
        assert r['qid']==k and z['texts'][0]==z['original']==pub[i]['texts'][0]
        x=np.stack([e[clean(t)] for t in z['texts']])
        assert np.allclose(x[0],orig[r['texts'][0]],atol=1e-5)
        q=orig[r['question']]
        j=lookup.index(k)
        v=metrics(x,q,allp[j],allp[(j+1)%len(lookup)])
        a=residual(x,q)@residual(allp,q).T
        assert np.allclose(a[:,j],v['residual'])
        outrows.append(dict(i=i+1,id=z['id'],qid=k,plan_index=j,
            values={m:s.tolist() for m,s in v.items() if m!='consensus'},
            margin_all=(a[1]-a[2]).tolist(),length=[len(t) for t in z['texts']]))
    write(out/'pairs.jsonl',outrows)
    lock(out,dict(analysis=sha(Path(__file__)),freeze=sha(f/'lock.json'),edits=sha(src),questions=lookup))
    print(len(outrows),len(lookup))

if __name__=='__main__':
    score(BASE/sys.argv[1])
