"""Independent checks of rankings, score bounds, training update and returned free generations."""
import itertools
from collections import Counter
from .freeze import *
from .assess import vector,summary

def audit(out):
    out.mkdir()
    report={}
    for n in ['smoke01','freeze01','edits01','stats02','fitshort01','fit01','transfer01']:
        check(BASE/n)
    prior=BASE/'stats01'
    latest=BASE/'stats02'
    for f in ('paired','two','six','edits'):
        assert sha(prior/(f+'.jsonl'))==sha(latest/(f+'.jsonl'))
    for m in ('residual','query','raw','wrong'):
        v=load(latest/'results.json')['edits']['all'][m]
        y=[z['metrics'][m] for z in read(latest/'edits.jsonl')]
        assert sum(y)==v['total'] and v['null']==0.5
    rows=read(BASE/'freeze01/choices.jsonl')
    sm=read(BASE/'smoke01/choices.jsonl')
    assert all(z['choice']==r['choice'] and z['pair']==r['pair'] for z,r in zip(sm,rows[:4],strict=True))
    report['smoke_error']=max(abs(i-j) for r,s in zip(sm,rows[:4],strict=True) for k in r['values'] for i,j in zip(r['values'][k],s['values'][k],strict=True))
    for name,key in [('stats02','residual'),('transfer01','conditional')]:
        data=read(BASE/name/'paired.jsonl')
        st=load(BASE/name/'results.json')
        target=st['contrasts']['uniform']['full'] if name=='stats02' else st['scores'][key]['delta']
        ds=[]
        for z in data:
            vals=[]
            for m in [key,'uniform']:
                s=vector(z['scores'][z['source'][m]])
                vals.append([1,5] if s is None else [s[4],s[4]])
            ds.append([0,0] if z['source'][key]=='uniform' else np.subtract(vals[0],vals[1][::-1]))
        assert np.allclose(np.mean(ds,0),np.array(target['bounds'])[:,4])
        report[key]=np.mean(ds,0).tolist()
    g=REV.parent
    run=g/'formal'
    meta=load(run/'verified.json')
    receipt=load(run/'receipt.json')
    assert meta['n']==140 and meta['empty']==0 and meta['updates']==33 and meta['receipt']==sha(run/'receipt.json')
    assert all(sha(run/k)==v for k,v in receipt['hashes'].items())
    assert meta['offline']==sha(run/'offline/verified.json')
    files={k:read(run/'generated'/(k+'.jsonl')) for k in ('base','ce','fixed','live')}
    assert files['base']==read(FOLDERS[0]/'generate/responses.jsonl')
    for k in ['ce','fixed','live']:assert files[k]==read(run/(k+'.jsonl'))
    x,y=[load(run/f'1216_{k}.json') for k in ['fixed','live']]
    assert all(len(r['steps'])==33 for r in (x,y))
    assert all(a['ids']==b['ids'] and a['lr']==b['lr'] for a,b in zip(x['steps'],y['steps'],strict=True))
    report['changed']=[[i for i,(j,k) in enumerate(zip(a['chosen'],b['chosen'],strict=True)) if j!=k] for a,b in zip(x['epochs'],y['epochs'],strict=True)]
    report['hashes']=len(receipt['hashes'])
    cases=[]
    for j,v in enumerate(rows):
        a={k:group[j] for k,group in files.items()}
        assert all(r['id']==v['id'] and r['prompt']==a['base']['prompt'] and r['prediction']==a['base']['prediction'] for r in a.values())
        h=dict(i=j+1,id=v['id'],qid=v['qid'],different=int(a['fixed']['content']!=a['live']['content']))
        for k,r in a.items():
            t=r['tokens']
            h[k]=dict(length=len(t),run=max(len(list(s)) for _,s in itertools.groupby(t)),
                six=max(Counter(tuple(t[i:i+6]) for i in range(len(t)-5)).values(),default=0))
        cases.append(h)
    report['changed_text']=summary(cases,[r['different'] for r in cases])
    report['free']={k:dict(cap=sum(v[k]['length']==192 for v in cases),same20=[v['i'] for v in cases if v[k]['run']>=20],
                          six4=[v['i'] for v in cases if v[k]['six']>=4]) for k in files}
    write(out/'compare.jsonl',cases)
    report['receipt']=meta['receipt']
    save(out/'summary.json',report)
    lock(out,dict(audit=sha(Path(__file__))))
    print(report)

if __name__=='__main__':audit(BASE/sys.argv[1])
