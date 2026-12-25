"""Read archived generation token IDs, independently of the grader's finish reason."""
from .prepare import get,many,save,write,sha,Path,sys
from .analyze import paired,summary
from ..grounded42.readout import key
from ..main24 import R as main
from ..correction22 import R,PREV
from collections import Counter
import re

def length(src,out,scored=False):
    if not scored:out.mkdir()
    files={'M1':key('rawce'),'M2':key('b'),'M2u':main/'equal_fit02/result/responses.jsonl',
           'demo':PREV/'demo_fit01/result/responses.jsonl','ce':R/'ce_fit02/result/responses.jsonl'}
    jobs={r['uid']:r['data'] for r in many(src/'jobs.jsonl')}
    rows=many(out/'scores.jsonl') if scored else many(src/'panel.jsonl')
    stops={151643,151645}
    stats={};splits={};records=[]
    for arm,f in files.items():
        assert get(f.parents[1]/'verified.json')['sha']==sha(f)
        cohort=[x for x in rows if x['arm']==arm]
        assert len(cohort)==140
        for r,y in zip(cohort,many(f),strict=True):
            assert y['id']==r['id'] and jobs[r['uid']]['MODEL']==y['content']
            t=y['tokens']
            assert 0<len(t)<=192 and (len(t)==192 or set(t)&stops)
            at=next((i for i,v in enumerate(t) if v in stops),None)
            if at!=None:assert set(t[at:])<=stops
            record=dict(arm=arm,i=r['i'],q=r['q'],uid=r['uid'],n=len(t),natural=at!=None,limit=len(t)==192,
                        tail=y['content'][-60:],punct=bool(re.search('[。？！.?!][”’」]*$',y['content'].strip())))
            r.update(record)
            records.append(record)
        capped=[r for r in cohort if not r['natural']]
        sub={'n':len(cohort),'stopped':len(cohort)-len(capped),'at_limit':sum(x['limit'] for x in cohort),
             'limit_no_stop':len(capped),'no_stop_end_punct':sum(x['punct'] for x in capped)}
        if scored:
            sub['capped']=summary(capped)
            sub['natural']=summary([r for r in cohort if r['natural']])
        stats[arm]=sub
    for a,b in [('M2','M1'),('M2u','M2'),('M2u','M1'),('ce','demo')]:
        x=[v for v in rows if v['arm']==a]
        y=[v for v in rows if v['arm']==b]
        assert [v['id'] for v in x]==[v['id'] for v in y]
        group={}
        for k,mask in [('natural',lambda u,v:u and v),('one_or_both_capped',lambda u,v:not(u and v))]:
            xy=[(i,j) for i,j in zip(x,y) if mask(i['natural'],j['natural'])]
            group[k]=dict(n=len(xy))
            if scored:
                group[k].update({m:paired(*zip(*xy),metric=m) for m in ['ic','content']})
        splits[a+'-'+b]=group
    save(out/'length.json',dict(arms=stats,groups=splits,code=sha(Path(__file__))))
    write(out/'length.jsonl',records)
    if not scored:print(stats,splits)
    else:print([(k,v['natural']['ic']) for k,v in splits.items()])
if __name__=='__main__':length(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='scored')
