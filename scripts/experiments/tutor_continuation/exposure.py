"""Post hoc mechanism audit on the trained pupils, never an evaluation score."""
from .plan import *
def common(a,b):
    return next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
def run(o):
    o.mkdir()
    b=o.parent
    data=rows(b/'cycle01_in/train.jsonl')
    prior=b.parent/'tutor_transfer_20261216_r1/phase03/result/live_train.jsonl'
    originals={x['i']:v['content'] for x,v in zip(data,rows(prior),strict=True)}
    seen=set()
    totals=[]
    for k in range(1,4):
        stage='cycle0'+str(k)
        assert read(b/('audit_'+stage)/'passed.json')['passed']
        f=b/stage/'result'
        seq=read(b/(stage+'_in')/'live.json')
        after={x['i']:v for x,v in zip(data,rows(f/'live_train.jsonl'),strict=True)}
        trace=[x for r in rows(f/'trace.jsonl') for x in r['rows']]
        for x,u in zip(seq,trace,strict=True):
            assert x['i']==u['i']
            i=x['i'];v=after[i];p=x['pre'];y=x['tail'];bad=x['bad'];l=len(p)
            m=common(v['tokens'],p+y)
            reached=max(0,min(len(y),1+m-l))
            a=x['x']+x['b']+x['y']
            rec=dict(k=k,i=i,q=x['q'],origin=x['origin'],unseen=(i,a) not in seen,changed=a!=originals[i],
                words=len(y),reached=reached,first=m>l,full=m>=l+len(y),repeat=x['b'] in v['content'],
                rank=u['rank'],weight=u['w'][0],weight_seen=sum(u['w'][:reached]),nll=sum(u['clear'])/len(y),
                post=sum(u['after'])/len(y),down=sum(u['after'])<sum(u['clear']),
                first_down=u['after'][0]<u['clear'][0],source=a,result=v['content'])
            add(o/'items.jsonl',rec);totals.append(rec);seen.add((i,a))
    result={}
    for k in [1,2,3,0]:
        ls=[r for r in totals if k==0 or r['k']==k]
        stats={key:sum(x[key] for x in ls) for key in ('words','reached','changed','unseen','first','full','repeat','down','first_down')}
        stats.update({key:sum(x[key] for x in ls)/len(ls) for key in ('nll','post','weight_seen')})
        stats.update(n=len(ls),entered=sum(x['reached']>0 for x in ls))
        print(k,stats)
        result[str(k)]=stats
    write(o/'summary.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
