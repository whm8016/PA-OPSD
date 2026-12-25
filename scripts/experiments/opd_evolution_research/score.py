"""Predeclared teacher contrast, question-weighted estimands, cluster percentile intervals."""
from .common import *
from collections import Counter,defaultdict
import math
import numpy as np
STATS=('margin','prob','valid','invalid','token','first','right','wrong','tie','norm_right','divergent_right')
def estimates(x):
    return {k:float(x[k]) for k in STATS[:6]} | dict(right=float(x['margin']>0),wrong=float(x['margin']<0),
      tie=float(x['margin']==0),norm_right=float(x['token']>0),divergent_right=float(x['first']>0))
def category(a,b):
    s=lambda v: 'r' if v>0 else 'w' if v<0 else 't'
    return s(a)+s(b)
def paired(data,keys,reps=10000,seed=1218):
    # Each question contributes one equally weighted record, even with both p and e.
    # Resample clusters, allowing multiplicities and partial clusters.
    by=defaultdict(list)
    for x in data:by[(x['cluster'],x['q'])].append([x[k] for k in keys])
    assert by and len({k[1] for k in by})==len(by)
    groups=defaultdict(list)
    for (c,q),a in sorted(by.items()):groups[c].append(np.mean(a,0))
    n=len(groups)
    count=np.array([len(v) for v in groups.values()])
    total=np.array([np.sum(v,0) for v in groups.values()])
    mean=total.sum(0)/count.sum()
    idx=np.random.default_rng(seed).multinomial(n,[1./n]*n,size=reps)
    dist=(idx@total)/(idx@count[:,None])
    lo,hi=np.quantile(dist,[.025,.975],axis=0)
    return dict(rows=len(data),questions=len(by),clusters=n,mean=dict(zip(keys,map(float,mean))),
       ci95={k:[float(a),float(b)] for k,a,b in zip(keys,lo,hi)})
def grouped(rows0):
    big=defaultdict(dict)
    for v in rows0:
        t=big[(v['idx'],v['k'])]
        assert v['arm'] not in t
        t[v['arm']]=v
    assert all(set(t)==set('PNMS') for t in big.values())
    return list(big.values())
def basic(g):
    z=g['P']
    return {k:z[k] for k in ('idx','u','q','cluster','k','strict','terminal','family','edits','len_good','len_bad')}
def contrast(g,test,base):
    x,y=g[test],g[base];a,b=estimates(x),estimates(y)
    return {**basic(g),**{k:a[k]-b[k] for k in STATS},'flip':category(y['margin'],x['margin']),
       'from':y['margin'],'to':x['margin'],'from_prob':y['prob'],'to_prob':x['prob'],
       'chg_first':category(y['first'],x['first']),'chg_norm':category(y['token'],x['token'])}
def groupstat(sub):
    out={}
    for key in ('MP','MN','MS','NP','SP','SN'):
        delta=[contrast(g,*key) for g in sub]
        r=paired(delta,STATS)
        for tag in ('flip','chg_first','chg_norm'):r[tag]=dict(Counter(x[tag] for x in delta))
        r['margin_increase']=sum(x['margin']>0 for x in delta)
        r['valid_increase']=sum(x['valid']>0 for x in delta)
        r['positive_both']=sum(x['valid']>0 and x['invalid']<0 for x in delta)
        out[key]=r
    for a in 'PNMS':
        obs=[{**basic(g),**estimates(g[a])} for g in sub]
        out[a]=paired(obs,STATS)
        out[a]['counts']={k:sum(int(x[k]) for x in obs) for k in STATS[6:]}
    return out
def line(name,contrast,s):
    v=s[contrast];a=v['mean'];lo,hi=v['ci95']['margin'];ct=v['flip'];p=v['ci95']['right']
    return (f"| {name} | {contrast[0]}−{contrast[1]} | {v['rows']}/{v['questions']}/{v['clusters']} | "
        f"{a['margin']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {100*a['prob']:+.1f} | {a['valid']:+.2f}/{a['invalid']:+.2f} | "
        f"{ct.get('wr',0)}/{ct.get('rw',0)}/{ct.get('ww',0)}/{ct.get('rr',0)} | "
        f"{100*a['right']:+.1f} [{p[0]*100:+.1f}, {p[1]*100:+.1f}] |")
def run(out,verified):
    src=read(use(verified,'verified.json'))
    assert src['mode']=='full' and src['ok']
    x=rows(use(verified,'samples.jsonl'))
    z=grouped(x);main=[g for g in z if g['P']['k']!='empty']
    both={q for q,n in Counter(g['P']['q'] for g in main).items() if n==2}
    assert len(both)==24 and len(main)==96
    cuts={'全部':main,'原对':[g for g in main if g['P']['k']=='p'],'原错':[g for g in main if g['P']['k']=='e'],
         '空前缀':[g for g in z if g['P']['k']=='empty'],'同题双层':[g for g in main if g['P']['q'] in both],
         '严格':[g for g in main if g['P']['strict']],'未结束':[g for g in main if not g['P']['terminal']],
         '结束':[g for g in main if g['P']['terminal']],'改动至少3':[g for g in main if g['P']['edits']>=3],
         '候选等长':[g for g in main if g['P']['len_good']==g['P']['len_bad']],
         '正确串长':[g for g in main if g['P']['len_good']>g['P']['len_bad']],
         '正确串短':[g for g in main if g['P']['len_good']<g['P']['len_bad']]}
    for tag in ('严格','同题双层'):
        for k in ('原对','原错'):cuts[tag+k]=[g for g in cuts[tag] if g['P']['k']==cuts[k][0]['P']['k']]
    results={k:groupstat(v) for k,v in cuts.items() if v}
    write(out/'analysis.json',results)
    detail=[{**contrast(g,'M','P'),'neutral':g['N']['margin'],'shuffled':g['S']['margin']} for g in z]
    lines(out/'samples.jsonl',detail)
    lines(out/'flips.jsonl',[v for v in detail if v['k']!='empty' and v['flip']!='rr'])
    tab=['# 同前缀数学续写的结果','',
      'P 公开，N 通用核对与中性材料，M 本题依据，S 其他题依据。三种追加材料等长。每题先均分，再等题权。按题簇重抽 10000 次，给出 95% 百分位区间。翻转为原始前缀计数，正误指两条续写中哪一条的整串概率较高。并列另存。','',
      '|范围|比较|前缀/题/簇|正确串对数优势变化|二选一概率差 pp|正确/错误串 logP 变化|纠正/破坏/仍错/仍对|排对变化 pp|',
      '|---|---|---|---|---|---|---|---|']
    for name,s in results.items():
        for k in (('MP','MN','MS','NP','SP') if name in ('全部','原对','原错','空前缀') else ('MP',)):
            tab.append(line(name,k,s))
    tab.extend(['','|范围|上下文|整串排对|冲突|并列|均词元排对|首处分歧排对|平均二选一概率|',
          '|---|---|---|---|---|---|---|---|'])
    for name,s in list(results.items())[:4]:
        for a in 'PNMS':
            c=s[a]['counts'];tab.append(f"| {name} | {a} | {c['right']} | {c['wrong']} | {c['tie']} | {c['norm_right']} | {c['divergent_right']} | {s[a]['mean']['prob']:.3f} |")
    tab.extend(['','概率差只在两串之间归一。没有自由改错、教学优劣或部署收益的含义。严格子集、长度、首分歧和均词元是敏感性核对。未在题库之外重抽候选。API 为 0，权重更新为 0。'])
    (out/'结果.md').write_text('\n'.join(tab)+'\n',encoding='utf8')
    print('\n'.join(tab[6:21]))
