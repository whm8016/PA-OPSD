"""Post-hoc checks of dependence on the explicit marker and repeated target questions."""
from .score import *
from collections import defaultdict
def run(o,src):
    b=o.parent;d=b/src
    result=read(d/'summary.json')
    assert result['sha']==digest(d/'all.jsonl')
    vs=rows(d/'all.jsonl')
    assert len(vs)==120 and summary(vs)==result['arms']
    by={(x['name'],x['i']):x for x in vs}
    assert len(by)==120
    ts=group()[1]
    assert all(x['target']==bool(x['explicit'] and x['ok'] and x['anchor'] in x['link']) for x in vs)
    alts=[dict(x,target=x['ok'] and x['anchor'] in x['link']) for x in vs]
    contrast={};o.mkdir()
    excluded={x['q'] for x in vs}
    assert len(excluded)==17
    for k in ('single','shuffle','anchor','plain'):
        wins=defaultdict(list);ab=[]
        for t in ts:
            i=t['i'];x,y=by['pair',i],by[k,i]
            assert x['q']==y['q'] and x['anchor']==y['anchor']
            for f in ['ok','target','history','math','assume','direct']:
                if x[f]!=y[f]:wins[f+('_up' if x[f] else '_down')].append(i)
            if x['text']==y['text']:wins['same'].append(i)
        for question in sorted(excluded):
            # Remove entire pairs affected by this current problem, in both arms.
            removed={x['anchor'] for x in vs if x['q']==question}
            kept=[x for x in vs if x['anchor'] not in removed]
            v=summary(kept)
            ab.append(dict(omit=question,n=v['pair']['pairs'],gain=v['pair']['both']-v[k]['both']))
        contrast[k]=dict(changes=dict(wins),leave_one_question=ab)
        print(k,dict(wins),'range',min(z['gain'] for z in ab),max(z['gain'] for z in ab))
    for x in vs:
        if x['ok'] and x['anchor'] in x['link'] and not x['explicit']:add(o/'strict_only.jsonl',x)
    cnt=Counter(x['q'] for x in vs if x['name']=='pair')
    ag=summary(alts)
    for k in ARMS:
        ag[k]['equal_question']=sum(x['target']/cnt[x['q']] for x in vs if x['name']==k)/len(cnt)
    out=dict(relax_marker=ag,contrasts=contrast,source=result['sha'])
    write(o/'summary.json',out)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
