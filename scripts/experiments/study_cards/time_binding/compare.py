"""Free 16-token openings. Keep every row and compare only like batches."""
from .pack import *
from .probe_stats import describe,verify,status
from itertools import combinations
import re
ARMS=('uniform','fixed','mixed')
def marks(x,r):
    assert (x['prompt'],x['prediction'],x['id'])==(r['prompt'],r['prediction'],r['id'])
    assert len(r['tokens'])<=16
    t=status(x,r['content'])
    assert all(r[k]==v for k,v in t.items())
    opened=r['tokens'][:4]==[30709,101181,3837,105189]
    assert opened==r['content'].startswith('小同学，刚才')
    cur,c,_=split(x)
    dt=lambda s:datetime.fromisoformat(date(s))
    hit=t['hit']
    gap=min(((dt(cur)-dt(u)).total_seconds() for u in c[H] if q(u)==t['first']),default=None)
    warn=hit and gap>=86400 and '刚才' in r['content'].split('['+t['first']+']')[0][-15:]
    return dict(text=r['content'],hit=hit,first=t['first'],gap=gap,opened=opened,stale=warn,
        clean=hit and not warn,silent=t['silent'],outside=t['outside'],wrong=t['wrong'],neutral=r['content'].startswith('小同学，之前'))

def assess(x,rows):
    v=[marks(a,b) for a,b in zip(x,rows,strict=True)]
    orders=[]
    for i in (0,2):
        n,f=v[i:i+2] if x[0]['near'] else v[i:i+2][::-1]
        orders.append(dict(near=n,far=f,cited=n['hit'] and f['hit'],time=n['opened'] and not f['opened'],
                           passed=n['hit'] and f['hit'] and n['opened'] and not f['opened']))
    return dict(original=orders[0],mirror=orders[1],passed=all(t['passed'] for t in orders),
        cited=all(t['cited'] for t in orders),time=all(t['time'] for t in orders),slots=sum(t['passed'] for t in orders))
def summarize(group,columns):
    out={'n':len(group),'questions':len(set(x['q'] for x in group))}
    for key,op in columns.items():
        vals={arm:[int(op(x[arm])) for x in group] for arm in ARMS}
        info={k:sum(a) for k,a in vals.items()}
        for u,v in combinations(ARMS,2):
            dif=[b-a for a,b in zip(vals[u],vals[v],strict=True)]
            info[v+'_vs_'+u]=describe(dif,[x['q'] for x in group])
        out[key]=info
    return out
def run(out,stage,audit):
    out.mkdir()
    p=BASE/'panel01';o=BASE/stage/'result';z=BASE/'probe01/result';prev=PREV/'probe01/result'
    receipt=load(BASE/audit/'verified.json')
    assert receipt['stage']==stage and receipt['done']==sha(o/'done.json') and receipt['ok']
    assert verify(BASE/'probe_stats01')['source']==sha(z/'done.json') and verify(PREV/'probe_stats01')['source']==sha(prev/'done.json')
    for f in [z,prev,o]:verify(f)
    dev=read(p/'dev.jsonl')
    orig=[read(f) for f in [prev/'uniform_free_original.jsonl',o/'fixed_dev.jsonl',o/'mixed_dev.jsonl']]
    raw=[dict(number=x['j']+1,id=x['id'],q=x['q'],**{k:marks(x,r) for k,r in zip(ARMS,rows,strict=True)})
         for x,*rows in zip(dev,*orig,strict=True)]
    assert len(raw)==140
    write(out/'dev.jsonl',raw)
    panel=[read(p/(k+'.jsonl')) for k in KEYS]
    paired=[]
    byarm={a:[read(z/('uniform_free_'+k+'.jsonl') if a=='uniform' else o/(a+'_'+k+'.jsonl')) for k in KEYS] for a in ARMS}
    for j,x in enumerate(zip(*panel,strict=True)):
        t=x[0];a=dict(number=t['j']+1,id=t['id'],q=t['q'],right=t['right'],wrong=t['wrong'],strict=t['strict'],gaps=t['gaps'])
        for arm,files in byarm.items():
            a[arm]=assess(x,[v[j] for v in files])
            a[arm]['batch_match']=files[0][j]['tokens']==orig[ARMS.index(arm)][t['j']]['tokens']
        paired.append(a)
    assert len(paired)==26
    write(out/'paired.jsonl',paired)
    columns={k:lambda r,k=k:r[k] for k in ['passed','cited','time','slots','batch_match']}
    for pos in ['original','mirror']:
        for key in ['passed','cited','time']:
            columns[pos+'_'+key]=lambda r,pos=pos,key=key:r[pos][key]
        for age in ['near','far']:
            for key in ['hit','opened','wrong','neutral','silent']:
                columns[pos+'_'+age+'_'+key]=lambda r,pos=pos,key=key,age=age:r[pos][age][key]
    stats={k:summarize([x for x in paired if x['strict'] or k=='all'],columns) for k in ('strict','all')}
    stats['dev']=summarize(raw,{k:lambda r,k=k:r[k] for k in ['hit','stale','clean','opened','neutral','silent','outside','wrong']})
    save(out/'summary.json',stats)
    for k,b in stats.items():
        print(k,{key:[c[arm] for arm in ARMS] for key,c in b.items() if isinstance(c,dict) and key in ('passed','cited','time','slots','batch_match','original_passed','mirror_passed','hit','stale','clean','opened','neutral','silent','wrong','outside')})
    save(out/'done.json',dict(api=0,entry=sha(Path(__file__)),sources=[sha(f/'done.json') for f in (z,prev,o)],hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
