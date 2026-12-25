"""Exploratory robustness to length, two-character lexical overlap, and a single cluster."""
from collections import Counter
import re,unicodedata
from .common import *
from .score import grouped,contrast,paired,STATS,category
def normalize(t):
    t=unicodedata.normalize('NFKC',t).lower()
    return re.sub(r'[\s。，！？、.,;；:：()（）]','',t)
def count(t,ys,n=2):
    a=normalize(t);b=normalize(ys)
    A=Counter(a[i:i+n] for i in range(len(a)-n+1));B=Counter(b[j:j+n] for j in range(len(b)-n+1))
    return sum((A&B).values())
def run(out,verified,bank):
    a=read(use(verified,'verified.json'))
    assert a['mode']=='full'
    z={k['idx']:k for k in rows(use(bank,'observations.jsonl'))}
    x=[g for g in grouped(rows(use(verified,'samples.jsonl'))) if g['P']['k']!='empty']
    contrasts=[]
    for g in x:
        t=contrast(g,'M','P');i=t['idx'];b=z[i]['annotation']
        vals=[count(b['note'],b[k]) for k in ['valid','invalid']]
        t.update(ov_g=vals[0],ov_b=vals[1],ov=vals[0]-vals[1],note=b['note'],length_bias=t['len_good']-t['len_bad'])
        contrasts.append(t)
    groups=dict(all=contrasts,overlap_eq=[y for y in contrasts if not y['ov']],
        no_lexical_edge=[y for y in contrasts if y['ov']<=0],lexical_edge=[y for y in contrasts if y['ov']>0],
        zero=[y for y in contrasts if not max(y['ov_g'],y['ov_b'])],
        least2=[y for y in contrasts if y['edits']>=3 and y['ov']<=0],
        same_len_noedge=[y for y in contrasts if not y['length_bias'] and y['ov']<=0])
    r={}
    for k,v in groups.items():
        if not v:continue
        result=paired(v,STATS)
        for key in ['flip','chg_first','chg_norm']:result[key]=Counter(i[key] for i in v)
        r[k]=result
    for threshold in (0.5,1.,2.):
        for field in ('from','to'):
            r[str(threshold)+field]=Counter('neutral' if abs(v[field])<=threshold else 'pos' if v[field]>0 else 'neg' for v in contrasts)
    jack=[dict(excluded=c,**paired([v for v in contrasts if v['cluster']!=c],['margin','right','norm_right'],20)['mean'])
            for c in sorted({v['cluster'] for v in contrasts})]
    r['leave_one_cluster_out']={k:[min(v[k] for v in jack),max(v[k] for v in jack)] for k in ['margin','right','norm_right']}
    lines(out/'samples.jsonl',contrasts);write(out/'summary.json',r)
    print([(k,v['questions'],round(v['mean']['margin'],3),v['flip'],v['chg_norm']) for k,v in r.items() if 'questions' in v])
    print(r['leave_one_cluster_out'])
