"""Look up exact, explicit history citations after retrieval and marking, offline."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,re
import numpy as np
from . import R,J,SRC,rows,sha,read,dump,lines,qid,card,header
from .compare import contrast
from .retrieve import METHODS,COMPARISONS

RULES=R/'专家引题复核约定.md'
PATTERN=r'(?:\[([0-9]{1,7})\]|【([0-9]{1,7})】|［([0-9]{1,7})］)'

def cited(s):
    return sorted(set(m[1] or m[2] or m[3] for m in re.finditer(PATTERN,s)),key=int)

def extract(text,now,prior,later,visible,equal):
    raw=cited(text)
    bins=defaultdict(list)
    for q in raw:
        if q==now:
            bins['current'].append(q)
        elif q not in prior:
            bins['same_time' if q in later else 'missing'].append(q)
        elif q in equal:
            bins['equal_template'].append(q)
        else:
            bins['eligible'].append(q)
            if q in visible:bins['on'].append(q)
            bins['correct_only' if prior[q]=={'正确'} else 'wrong_only' if prior[q]=={'错误'} else 'both'].append(q)
    assert len(raw)==sum(len(bins[k]) for k in ('current','missing','same_time','equal_template','eligible'))
    bins['brackets']=raw
    bins['outside']=sorted(set(raw)-{now}-set(visible),key=int)
    return dict(bins)

def tally(vs,key):
    kinds=['brackets','current','same_time','equal_template','missing','outside','eligible','on','correct_only','wrong_only','both']
    active=[v['refs'][key] for v in vs]
    z={k:dict(people=sum(bool(x.get(k,[])) for x in active),refs=sum(len(x.get(k,[])) for x in active)) for k in kinds}
    z.update(only_wrong_people=sum(bool(x.get('eligible')) and set(x.get('wrong_only',[]))==set(x['eligible']) for x in active),
        all_out_people=sum(bool(x.get('eligible')) and not x.get('on') for x in active))
    return z

def main(out):
    from ..education21.records import TRAIN,TABLE,EXPECTED,fields
    from ..study_cards.classifier_content import unpack
    v=R/out
    v.mkdir()
    assert sha(TRAIN)==EXPECTED[TRAIN] and sha(TABLE)==EXPECTED[TABLE]
    table={u['question_id']:u['cluster'] for u in rows(TABLE)}
    fit=read(R/'plan.json')['fit']
    all_records={x['sample_id']:x for x in rows(TRAIN) if x['sample_id'] in set(fit)}
    assert len(all_records)==len(fit)==128
    ex=rows(J/'a.jsonl');dk=rows(J/'b.jsonl');co=rows(R/'targets/clean.jsonl')
    earlier=R/'long01'
    locks=read(R/'longv01/verified.json')
    assert locks['source']==sha(earlier/'summary.json') and sha(earlier/'judged.jsonl')==read(earlier/'summary.json')['source']
    results=rows(earlier/'judged.jsonl')
    view=[]
    for i,(key,x,y,c,pick) in enumerate(zip(fit,ex,dk,co,results,strict=True),1):
        assert key==x['id']==y['id']==c['id'] and x['public']==y['public']==c['public']
        r=all_records[key]
        orig=json.loads(r['messages'][2]['content'])
        assert orig['content']==x['content']
        cur,old=unpack(r)
        assert cur==header(x).removeprefix('当前题\n') and pick['q']==qid(x)
        before=fields(cur)['date']
        visible={h.splitlines()[0][1:-1] for h in card(x)['可引用历史']}
        prior=defaultdict(set);same=set();equal=set()
        for t in old:
            z=fields(t);q=z['qid']
            assert z['date']<=before
            if z['date']==before:
                same.add(q)
                continue
            prior[q].add(z['result'])
            if table[q]==table[qid(x)]:equal.add(q)
        assert visible<=set(prior)
        claims={}
        for k,s in [('content',orig['content']),('reason',orig['reason']),('union',orig['reason']+'\n'+orig['content']),
                     ('old',y['content']),('revised',c['content'])]:
            claims[k]=extract(s,qid(x),prior,same,visible,equal)
        chosen={k:z['old'] if z else None for k,z in pick['methods'].items()}
        assert all(old in prior and old not in equal for old in chosen.values() if old)
        assert not claims['revised']['outside'] and not claims['revised']['current']
        view.append(dict(i=i,q=qid(x),refs=claims,chosen=chosen))
    lines(v/'citations.jsonl',view)
    stats={k:tally(view,k) for k in view[0]['refs']}
    measures={}
    for field in ['content','reason','union']:
        subset=[t for t in view if t['refs'][field]['eligible']]
        vals={m:np.array([t['chosen'][m] in t['refs'][field]['eligible'] for t in view],float) for m in METHODS}
        pooled={k:int(q.sum()) for k,q in vals.items()}
        qids=[t['q'] for t in view]
        pairs={a+'-'+b:contrast(vals[a],vals[b],qids) for a,b in COMPARISONS}
        measures[field]=dict(n=len(view),has=len(subset),hits=pooled,pairs=pairs)
        print(field,len(subset),pooled)
    info=dict(stats=stats,checks=measures,policy=sha(RULES),query=PATTERN,verified=sha(R/'longv01/verified.json'),
          ids=sha(R/'plan.json'),program=sha(SRC/'references.py'),source=sha(TRAIN),contents_equal=128,n=128,
          api=0,replied=0,labels=sha(v/'citations.jsonl'),inputs={p.as_posix():sha(p) for p in
          [J/'a.jsonl',J/'b.jsonl',R/'targets/clean.jsonl',earlier/'judged.jsonl',TABLE]})
    dump(v/'summary.json',info)
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isalnum()
    main(sys.argv[1])
