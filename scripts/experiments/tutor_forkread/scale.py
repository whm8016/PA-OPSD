"""Post hoc sensitivity to the probability scale. No new GPU or external calls."""
from .study import *
def run(o):
    o.mkdir();b=o.parent
    by={(x['net'],x['arm'],x['i']):x for x in rows(b/'fit03/result/recheck.jsonl')}
    assert read(b/'fit03/result/done.json')['sha']==digest(b/'fit03/result/recheck.jsonl')
    people=rows(b/'fit02_in/anchors.jsonl')
    report={}
    for mode in ['raw','proc']:
        for log in [False,True]:
            def val(n,k,i):
                opts=by[n,k,i][mode+'_info']['options']
                v=sum(opts[u]['p'] for u in ['你','我们'])
                return math.log(v/(1-v)) if log else v
            for clean in [False,True]:
                for n in ['parent','fixed','live']:
                    for ref in ['generic','first','plain']:
                        ts=[x for x in people if x['at_risk'] and (not clean or x['clean'])]
                        d=lambda net,i:val(net,'ordered',i)-val(net,ref,i)
                        ds=[d(n,t['i']) for t in ts]
                        key='_'.join([mode,'logit' if log else 'p','strict' if clean else 'all',n,ref])
                        report[key]=dict(effect=describe(ds),change=describe([u-d('parent',t['i']) for u,t in zip(ds,ts)]))
                        if ref=='generic' and not clean:print(key,round(mean(ds),5),report[key]['change'])
    write(o/'report.json',report)
if __name__=='__main__':run(Path(sys.argv[1]))
