"""Join frozen choices, review results, and references only after choosing. Report complete denominators."""
import json,re,sys,csv
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from .live_gpu import ROOT,rows,dump,read,sha
from .cardpool import lines
from .quality_select import B,F,Q
from .live import fields
V=B/'minimal420_20261222_r1/freeze03/audit.jsonl'
def variants(z):
    p=z['positions']
    return {**{k+str(n):p[k][:n] for k in ('rule','learn','recent') for n in [1,2]},'compact':p['compact']}
def records(z,ps):return [z['docs'][str(j)] for j in ps]
def train(out):
    src=Q/'select01/train.jsonl'
    assert read(Q/'select01/status.json')['train']==sha(src)
    ref={x['id']:x for x in rows(V)}
    data=rows(src);assert len(data)==420
    demo={x['id']:x for x in rows(F/'audit01/sft420_evidence_checked.jsonl')}
    results=[];summary=defaultdict(Counter)
    for z in data:
        name=z['id'];g=ref[name];expected={t['record'] for t in g['selected']}
        r=dict(id=name,i=g['i'],current=z['now'],target=demo[name]['content'],expected=sorted(expected),panel={})
        for key,ps in variants(z).items():
            shown=records(z,ps)
            m=summary[key]
            missing=expected-set(shown)
            m.update(n=1,events=len(expected),shown=len(shown),retained=len(expected)-len(missing),
                all_cited=bool(expected) and not missing,partial=bool(missing and expected&set(shown)),
                no_support=bool(expected and expected.isdisjoint(shown)),missing=bool(missing),
                no_cite=not expected,extra_only=bool(shown and not expected),exact=set(shown)==expected)
            r['panel'][key]=dict(shown=shown,missing=sorted(missing))
        results.append(r)
    dump(out/'config.json',dict(api=0,source=sha(src),code=sha(Path(__file__)),gold=sha(V)))
    dump(out/'summary.json',summary)
    lines(out/'train.jsonl',results)
    print(dict(summary))
def compare(out,blind):
    src=Q/'select01/dev.jsonl'
    assert read(Q/'select01/status.json')['dev']==sha(src)
    loc=Q/blind
    assert read(loc/'config.json')['blind']==sha(Q/'select01/blind.jsonl')
    ref=rows(B/'harness_review_20261222_r1/measure01/dev.jsonl')
    assert len(ref)==140
    summaries=defaultdict(Counter);differences=Counter()
    cases=[]
    for i,(z,g) in enumerate(zip(rows(src),ref,strict=True),1):
        assert z['id']==g['key']
        d=loc/f'{i:03}.json'
        ratings=read(d)['scores'] if d.exists() else {}
        case=dict(i=i,id=z['id'],current=z['now'],ref=g['refs'],panel={})
        for key,ps in variants(z).items():
            values=[]
            for j in ps:
                t=z['docs'][str(j)];q=fields(t)['qid']
                score,reason=ratings.get(z['labels'][str(j)],[-2,'请求失败'])
                values.append(dict(q=q,pos=j,score=score,reason=reason,in_gold=q in g['refs'],raw=t))
            m=summaries[key]
            best=max((e['score'] for e in values),default=-3)
            m.update(n=1,shown=len(ps),any_useful=best>=2,any_direct=best==3,
                     any_hit=any(t['in_gold'] for t in values),empty=not values,
                     any_bad=any(t['score'] in (0,1) for t in values),unknown=best==-1,
                     failed=best==-2,any_nonref_useful=any(t['score']>=2 and not t['in_gold'] and bool(g['refs']) for t in values))
            for t in values:
                m.update({str(t['score']):1})
                if g['refs'] and not t['in_gold']:m.update(other=1,other_useful=t['score']>=2)
            case['panel'][key]=values
        a,b=[case['panel'][k+'1'][0] for k in ('rule','learn')]
        if a['pos']!=b['pos']:
            if min(a['score'],b['score'])<0:w='不确定'
            else:w='规则' if a['score']>b['score'] else '学习' if a['score']<b['score'] else '同分'
        else:w='选题相同'
        differences[w]+=1
        case['winner']=w
        cases.append(case)
    cluster=defaultdict(float)
    for case in cases:
        a,b=[case['panel'][k+'1'][0] for k in ('rule','learn')]
        cluster[fields(case['current'])['qid']]+=int(b['score']>=2)-int(a['score']>=2)
    vals=np.array(list(cluster.values()))
    n=np.array([sum(fields(x['current'])['qid']==k for x in cases) for k in cluster])
    rng=np.random.default_rng(42)
    ix=rng.integers(len(vals),size=(10000,len(vals)))
    diff=vals[ix].sum(axis=1)/n[ix].sum(axis=1)
    lines(out/'dev.jsonl',cases)
    with (out/'dev.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('序号 当前题 规则旧题 规则分 理由 学习旧题 学习分 理由 单题比较 参考题号 规则位置 学习位置'.split())
        for x in cases:
            a,b=[x['panel'][k+'1'][0] for k in ('rule','learn')]
            w.writerow([x['i'],x['current'],a['raw'],a['score'],a['reason'],b['raw'],b['score'],b['reason'],x['winner'],','.join(x['ref']),a['pos'],b['pos']])
    usage=Counter()
    for p in (loc/'calls').glob('*.json'):
        usage.update({k:v for k,v in (read(p).get('usage') or {}).items() if type(v)==int})
    dump(out/'config.json',dict(source=sha(src),calls=blind,entry=sha(Path(__file__)),seed=42,n=140))
    stats=dict(summary=summaries,difference=differences,ci=np.quantile(diff,[.025,.975]).tolist(),
               n_clusters=len(n),usage=usage,calls=len(list((loc/'calls').glob('*.claim'))))
    dump(out/'summary.json',stats)
    print(stats)
if __name__=='__main__':
    if len(sys.argv)==2:train(Path(sys.argv[1]))
    else:compare(Path(sys.argv[1]),sys.argv[2])
