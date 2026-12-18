"""Disentangle promoting a shared success (existing E) from backfilling candidates."""
from .fuse import *
from .results import pair
from collections import Counter

def run(out):
    out.mkdir()
    p=BASE/'fuse01'
    checked(p)
    checked(BASE/'score_fuse01')
    inputs=rows(p/'candidates.jsonl')
    report={}
    for j,g in enumerate(('stage','dev')):
        data=rows(BASE/'score_fuse01'/(g+'.jsonl'))
        for x,y in zip(inputs[j*140:(j+1)*140],data,strict=True):
            assert x['id']==y['id']
            a,b=x['positions']['old'],x['positions']['new']
            good=set(x['good'])
            # Map public positions to strings accepted by the exact existing implementation.
            encode=lambda z:str(z)+(' 结果: 正确' if z in good else ' 结果: 错误')
            e=[int(s.split()[0]) for s in shared_first(list(map(encode,a)),list(map(encode,b)))]
            y['E']=dict(first=bool(set(y['refs'])&set(e[:1])&good))
            y['E_order']=e
            add(out/(g+'.jsonl'),y)
        valid=[x for x in data if x['refs']]
        stats={a+'_'+b:pair(valid,a,b,'first') for a,b in [('new','E'),('E','same'),('E','fill'),('new','fill')]}
        report[g]=stats
        print(g,[(k,v['old'],v['new'],v['ci'],v['sign_p']) for k,v in stats.items()])
    write(out/'stats.json',report)
    write(out/'done.json',dict(api=0,source=digest(BASE/'score_fuse01/done.json'),code=digest(__file__),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
