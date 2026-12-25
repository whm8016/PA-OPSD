"""Read original results directly. Verify joins and paired counts with a second implementation."""
from .common import *
from .target_review import V4
from statistics import mean
from collections import Counter
from operator import itemgetter
import sys,numpy as np
out=Path(sys.argv[1]);bundle=ROOT/sys.argv[2]
stats=read(bundle/'report.json')
assert sha(bundle/'report.json')==read(bundle/'status.json')['report']
reviews=ROOT/'review01/marks.txt'
dump(out/'config.json',dict(stats=sha(bundle/'report.json'),marks=sha(reviews),source=sha(Path(__file__)),api=0))
marks_by_key={}
for line in reviews.read_text(encoding='utf8').splitlines():
    if not line or line.startswith('#'):continue
    row,*codes=line.split('|')[0].strip().split()
    for j,s in enumerate(codes):marks_by_key[row+chr(97+j)]=s
review={}
for path in sorted((ROOT/'stream01').glob('key*.jsonl')):
    for item in rows(path):
        for k in item['arms']:review[k,item['i']]=marks_by_key[item['label']]
for line in (V4/'review01/marks.txt').read_text(encoding='utf8').splitlines():
    j,s,*_=line.split();review['retrained',int(j)]=s
ids=[x['id'] for x in rows(ROOT/'freeze01/manifest.jsonl')]
assert len(ids)==140 and len(review)==560
source=rows(ROOT/'content01/all.jsonl')+[{**t,'arm':'retain'} for t in rows(BASELINE/'results.jsonl')]+[
    {**t,'arm':'retrained'} for t in rows(V4/'score01/results.jsonl')]
q=[x['qid'] for x in rows(ROOT/'freeze01/manifest.jsonl')]
assert len(source)==560 and len(set(q))==92
cols=['history_score','strategy_score','coherence_score','comprehension_score']
get=itemgetter(*cols)
memo={};result={}
for name in ('old','new','retain','retrained'):
    refs={t['id']:t['result']['scores'] for t in source if t['arm']==name}
    assert set(refs)==set(ids)
    data=stats['arms'][name];t=data['count']
    content=[mean(get(refs[i])) for i in ids]
    codes=[review[name,j] for j in range(1,141)]
    fact=[int(any(c in a for c in 'XQRPCKTM')) for a in codes]
    assert sum(fact)==t['risk'] and sum('R' in a for a in codes)==t['R']
    assert sum(a[0]=='H' for a in codes)==t['history_used']
    assert sum(a=='N' or a.startswith('N') for a in codes)+sum(fact)+t['certain']+t['broad']-t['risk']==140
    assert mean(content)==data['mean']['content'] and mean(float(refs[i]['overall_score']) for i in ids)==data['mean']['overall']
    memo[name]=(content,fact)
    result[name]=dict(content=mean(content),risk=sum(fact),R=t['R'])
# Sorted string question IDs, same seed, but aggregate the paired totals by simple indexed sampling instead of multinomial weights.
keys=sorted(set(q));groups=[[j for j,h in enumerate(q) if h==k] for k in keys]
take=np.random.default_rng(42).integers(len(keys),size=(20000,len(keys)))
den=np.array([len(t) for t in groups])[take].sum(axis=1)
for tag,a,b in [('paired','old','new'),('supplement','new','retrained'),('end_to_end','old','retrained')]:
    result[tag]={}
    for dim,u,v in zip(['content','risk'],memo[a],memo[b]):
        diff=[y-x for x,y in zip(u,v)]
        sample=np.array([sum(diff[j] for j in t) for t in groups])[take].sum(axis=1)/den
        val=stats[tag]['metrics'][dim]
        assert abs(mean(diff)-val['delta'])<1e-12
        assert (sum(d>0 for d in diff),diff.count(0),sum(d<0 for d in diff))==(val['up'],val['flat'],val['down'])
        ci=np.percentile(sample,[2.5,97.5])
        assert np.max(np.abs(ci-val['ci']))<1e-12
        result[tag][dim]=ci.tolist()
dump(out/'verified.json',result)
print('validated 560 scores and labels, 6 intervals')
