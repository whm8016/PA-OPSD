"""Reconcile against earlier text judgments and raw greedy predictions."""
from .bank import *
from .deployment import ARMS
from statistics import mean
from collections import defaultdict
def run(o):
    o.mkdir();b=o.parent
    text=rows(b/'direct_score01/items.jsonl')
    old={v['key']:v for v in rows(B/'impact02/labeled.jsonl')}
    summary=read(b/'direct_score01/summary.json')
    assert summary['marks']==digest(b/'direct_marks.json') and len(text)==110
    changes=set();data={}
    for tag in ARMS:
        parent=tag=='parent'
        root=b/('probe01' if parent else 'short01')/'result'
        refs=['omit149','initial_extra'] if parent else [tag,tag+'_extra']
        raw=sum((rows(root/(f+'.jsonl')) for f in refs),[])
        local=[v for v in text if v['tag']==tag]
        assert len(raw)==len(local)==22
        groups=defaultdict(list);legacy=0
        for y,v,t in zip(raw,local,rows(b/'direct01/people.jsonl'),strict=True):
            assert y['id']==t['id'] and v['i']==t['i'] and y['prompt']==t['prompt'] and v['text']==y['content']
            assert v['ok']==(bool(truth(t,y['content'])) and v['code']=='ok')
            groups[v['q']].append(v['ok'])
            if v['key'] in old:
                u=old[v['key']]
                assert u['text']==v['text'] and u['i']==v['i']
                hit=bool(v['first']) and u['code']=='ok'
                if hit!=v['ok']:changes.add((u['i'],v['j'],u['code'],v['code']))
                legacy+=hit
            else:legacy+=v['ok']
        assert len(groups)==10
        rawsum=sum(sum(q) for q in groups.values())
        assert rawsum==summary['arms'][tag]['ok']
        data[tag]=dict(checked=rawsum,older_if_available=legacy,question_mean=mean(mean(g) for g in groups.values()),
            no_target=sum(sum(g) for k,g in groups.items() if k!='2189'),unclear=sum(v['code']=='unclear' for v in local))
        print(tag,data[tag])
    assert changes=={(48,13,'ok','unclear')}
    matched=len({r['key'] for r in text}&old.keys())
    write(o/'recheck.json',dict(data=data,overlap=matched,disagree=sorted(changes)))
if __name__=='__main__':run(Path(sys.argv[1]))
