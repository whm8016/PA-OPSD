"""Does the fixed 28-person Content panel contain the concrete changes seen locally? No API imports."""
from .common import *
from collections import Counter,defaultdict
from math import comb
from fractions import Fraction
CONTRASTS=('live-fixed','lesson-neutral','live-ce','fixed-ce','lesson-continue','lesson-live','continue-live','neutral-live')
SIZES={'text_unseen':(47,9),'text_seen':(39,8),'image':(54,11)}
def allocation(panels):
    # Theoretical reference only. The actual sample is the single, predetermined hash order.
    hist={0:Fraction(1)}
    for n,d,k in panels:
        assert 0<=d<=n and 0<=k<=n
        h=Counter()
        for x in range(max(0,d+k-n),min(d,k)+1):
            p=Fraction(comb(k,x)*comb(n-k,d-x),comb(n,d))
            for a,b in hist.items():h[x+a]+=p*b
        hist=h
    assert sum(hist.values())==1
    return dict(expected=float(sum(k*p for k,p in hist.items())),counts={k:float(p) for k,p in sorted(hist.items())})
def summary(rows0):
    marks=[t for t in rows0 if t['delta'] is not None]
    return dict(n=len(rows0),official=len(marks),unscored=len(rows0)-len(marks),identical=sum(t['same'] for t in rows0),
        removed=sum(t['assertion']<0 for t in rows0),added=sum(t['assertion']>0 for t in rows0),
        text=sum(t['math'] is not None for t in rows0),
        math_gain=sum(t['math']==1 for t in rows0),math_loss=sum(t['math']==-1 for t in rows0),
        joint_gain=sum(t['joint']==1 for t in rows0),joint_loss=sum(t['joint']==-1 for t in rows0),
        score_change=sum(t['delta'] for t in marks) if marks else None,
        linked_n=sum(t['assertion']!=0 for t in marks),
        linked_change=sum(t['delta'] for t in marks if t['assertion']!=0) if any(t['assertion'] for t in marks) else None)

def run(out,claims,content):
    ref=read(use(content,'verified.json'));score=read(use(content,'summary.json'))
    assert ref['observations']==168 and ref['usage']['attempted']==157
    items=rows(use(content,'samples.jsonl'))
    subset={x['index'] for x in items}
    sources={x['model'] for x in items}
    panel={(t['index'],t['model']):t for t in items}
    full={(t['idx'],t['variant']):t for t in rows(use(claims,'samples.jsonl')) if t['variant'] in sources}
    assert len(subset)==28 and len(panel)==168 and len(full)==840 and len(sources)==6
    assert all(k.endswith('_42@J') for k in sources)
    targets=sorted(range(140));existing=defaultdict(list)
    stratum={}
    for i in targets:
        group=[full[i,k] for k in sources];x=group[0]
        assert all(len({t[k] for t in group})==1 for k in ('idx','q','id','cluster','image','old_overlap','input_hash'))
        s='image' if x['image'] else 'text_seen' if x['old_overlap'] else 'text_unseen'
        existing[s].append((hashstr('opd3/1218/'+x['id']),i));stratum[i]=s
        for k in sources:
            if i not in subset:continue
            v=panel[i,k];u=full[i,k]
            assert v['stratum']==s and u['contents']==v['body']
            assert all(u[f]==v[f] for f in ('unsupported','finished','input_hash','id','q'))
    for s,(n,k) in SIZES.items():
        order=sorted(existing[s])
        assert len(order)==n and [i in subset for _,i in order]==[i<k for i in range(n)]
        assert all(panel[i,a]['rank']==rank for rank,i in order[:k] for a in sources)
    result={};logs=[]
    for name in CONTRASTS:
        a,b=[k+'_42@J' for k in name.split('-')]
        table=[]
        for i in targets:
            x,y=full[i,a],full[i,b]
            same=x['contents']==y['contents']
            claim=x['unsupported']-y['unsupported']
            math=None if x['image'] else x['finished']-y['finished']
            joint=None if x['image'] else x['actual_joint']-y['actual_joint']
            delta=None
            if i in subset:
                left,right=panel[i,a],panel[i,b]
                if same:assert left['request']==right['request'] and left['scores']==right['scores']
                if left['scores'] and right['scores']:
                    delta=left['scores']['overall_score']-right['scores']['overall_score']
            table.append(dict(name=name,idx=i,sample=i+1,q=x['q'],cluster=x['cluster'],stratum=stratum[i],
                 selected=i in subset,same=same,assertion=claim,math=math,joint=joint,delta=delta))
        logs.extend(table)
        split={'all':table,'selected':[t for t in table if t['selected']],'rest':[t for t in table if not t['selected']]}
        result[name]=z={k:summary(g) for k,g in split.items()}
        z['strata']={s:{k:summary([t for t in g if t['stratum']==s]) for k,g in split.items()} for s in SIZES}
        panels=[(n,d,z['strata'][s]['all']['removed']+z['strata'][s]['all']['added']) for s,(n,d) in SIZES.items()]
        dist=allocation(panels)
        obs=z['selected']['removed']+z['selected']['added']
        z['reference']=dict(**dist,observed=obs,cumulative=sum(v for k,v in dist['counts'].items() if k<=obs))
        actual=score['deltas'][name]['all']
        assert z['selected']['official']==actual['n'] and actual['points']==z['selected']['score_change']
        print(name,z['all']['removed'],z['all']['added'],z['selected']['removed'],z['selected']['added'],obs,round(dist['expected'],2))
    lines(out/'samples.jsonl',logs);write(out/'report.json',result)
    write(out/'info.json',dict(api=0,steps=0,claims=claims,content=content,n=len(logs),panel=len(subset)))
