"""Observable copying and formatting. Do not use these as semantic error labels."""
import re,sys
from collections import Counter
from . import R,J,read,rows,lines,dump,sha,card,qid,header,inputs,fixture
from .readout import key
from ..dk_joint42.history import archive,examine
from ..dk_teacher128.evidence import date
from .cohort import oldq
from .judge import job

def observe(x,e,s):
    evidence=examine(x,e,s)
    visible=card(x)['可引用历史']
    cited=set(evidence['visible'])
    current=date(header(x))
    prior={oldq(y):y for y in visible}
    days=[]
    for k in cited:
        times=[z for z in visible if oldq(z)==k]
        days.extend(date(v)[:10] for v in times)
    pattern=r'\[(\d+)\]|【(\d+)】'
    result=dict(any_number=bool(re.search(pattern,s)),matched=bool(cited),
        outside=bool(evidence['outside']),unknown=bool(evidence['never']),any_praise_on_miss=bool(evidence['praise_candidates']),
        address=s.startswith('小同学'),recent='刚才' in s,deduce='说明你' in s,master='掌握' in s,
        fast=bool(re.search('很快|一眼|一下子|又快又准',s)),no_card=not visible,
        previous_day_only=bool(days and all(d<current[:10] for d in days) and '刚才' in s),
        invoked=bool(cited or evidence['generic_cue']))
    return dict(id=x['id'],qid=qid(x),features=result,visible_ids=sorted(cited),
                matches=sorted(k for k in prior if k in cited),outside=evidence['outside'])

def one(out,tag,students,answers):
    vs=[dict(i=i,**observe(x,e,s)) for i,((x,e),s) in enumerate(zip(students,answers,strict=True),1)]
    f=out/(tag+'.jsonl')
    lines(f,vs)
    return dict(n=len(vs),sha=sha(f),**{k:sum(x['features'][k] for x in vs) for k in vs[0]['features']})

def main(home):
    stat=read(home/'stats.json')
    assert stat['answers']==sha(home/'answers.jsonl')
    d=home/'format'
    d.mkdir()
    a,b,dev=inputs()
    fit=archive(False);test=archive(True)
    bind=rows(home/'answers.jsonl')
    assert [y['id'] for y in bind]==[x['id'] for x,e in test]==[x['id'] for x in dev]
    ans={}
    for label,ds in [('expert',a),('old',b),('approved',fixture('clean')),('truncated',fixture('trim'))]:
        assert [x['id'] for x,e in fit]==[t['id'] for t in ds]
        ans[label]=one(d,label,fit,[t['content'] for t in ds])
    for k in stat['groups']:
        assert sha(key(k))==stat['stats'][k]['sha']
        ans[k]=one(d,k,test,[z[k]['content'] for z in bind])
        selected=[z[k]['mark'] for z in bind]
        if selected[0]:
            facts=rows(d/(k+'.jsonl'))
            same=[m['code'] for m,t in zip(selected,facts) if t['features']['matched']]
            ans[k]['among_cited']={'n':len(same),'process':sum('H' in z for z in same),'fact':sum(bool(set('HOK')&set(z)) for z in same),
                'supported':sum('L' in z and not set('HOK')&set(z) for z in same)}
    for k,v in ans.items():print(k,v['n'],v['matched'],v['recent'],v['previous_day_only'],v.get('among_cited'))
    dump(d/'stats.json',ans)
if __name__=='__main__':main(R/sys.argv[1])
