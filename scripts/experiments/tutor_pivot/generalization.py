"""Post-hoc observational check only. No filtering or rescoring the deployment panel."""
from .prepare import *
from ..tutor_admit.analysis import paired
import hashlib
from statistics import mean
def review(o):
    prev=PRE.parent/'tutor_combine_20261217_r1/trend01'
    ref=read(prev/'report.json')
    assert digest(prev/'items.jsonl')==ref['sha']
    data=rows(prev/'items.jsonl')
    assert digest(PRE/'panel01/dev.jsonl')==read(PRE/'panel01/manifest.json')['files']['dev.jsonl']
    ts=rows(PRE/'panel01/dev.jsonl');by={(x['i'],x['name']):x for x in data}
    assert len(ts)==140 and len(by)==len(data)==840
    o.mkdir();counts={};pairs={}
    for key in ['parent','live1','live2','fixed2','live','fixed']:
        xs=[]
        for t in ts:
            x=by[t['i'],key]
            q,good,bad=facts(t)
            assert x['q']==q and t['id']==x['id'] and x['key']==hashlib.sha256((x['id']+'|'+x['text']).encode()).hexdigest()
            head,stop,body=x['text'].partition('。')
            valid=eligible(head+stop,good,bad)
            z=dict(name=key,i=t['i'],q=q,key=x['key'],avg=x['score']['avg'],first=head+stop,
                valid=valid,word=valid and body.startswith('在'),stem=valid and body.startswith('在那道题里，'),
                personal=valid and body.startswith('在那道题里，你'),old=valid and body.startswith('在['),
                greeting=head.startswith('小同学'))
            xs.append(z);x.update(z);add(o/'mapped.jsonl',z)
        counts[key]=dict(n=len(xs),avg=mean(x['avg'] for x in xs),**{k:sum(x[k] for x in xs) for k in ('valid','word','stem','personal','old','greeting')})
        assert abs(counts[key]['avg']-ref['all']['table'][key]['means']['avg'])<1e-9
        print(key,counts[key])
    for a,k in [('live2','fixed2'),('live','fixed'),('live','parent')]:
        out={}
        for field in ['avg','word','valid','stem','personal']:
            out[field]=paired([(facts(t)[0],by[t['i'],a][field]-by[t['i'],k][field]) for t in ts])
        same=sum(by[t['i'],a]['first']==by[t['i'],k]['first'] for t in ts)
        pairs[a+'-'+k]=dict(same_first=same,comparisons=out)
    write(o/'summary.json',dict(table=counts,paired=pairs,source=ref['sha'],sha=digest(o/'mapped.jsonl'),api=0))
if __name__=='__main__':review(Path(sys.argv[1]))
