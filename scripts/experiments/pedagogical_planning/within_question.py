"""Descriptive ordinal association. Keep every pair and use shared missing-score completions."""
from .common import *
import itertools
import numpy as np
CONTRACT=NEW/'同题连续值补充约定.md'
LEVELS=['own','total','other','own_increment','other_increment']
MORE=['own_vs_total','own_vs_other','increment_compare']
def sgn(x):return 1 if x>1.e-9 else -1 if x< -1.e-9 else 0
def features(x):
    a=x['score']
    return [a['own'],a['total'],a['other'],a['own']-a['total'],a['other']-a['total']]
def value_matrix(g):
    gaps=[(x['u'],k) for x in g for k in ('ask','hint') if x['values'][k] is None]
    assert len(gaps)==5 and len(set(gaps))==5
    fills=np.array(list(itertools.product(range(1,6),repeat=len(gaps))),dtype=np.int16).T
    def value(t,k):
        v=t['values'][k]
        if v is None:return fills[gaps.index((t['u'],k))]
        a=v['overall_score'];assert type(a)==int and 1<=a<=5
        return a
    out={x['u']:np.zeros(3125,dtype=np.int16)+value(x,'ask')-value(x,'hint') for x in g}
    return gaps,fills,out
def intervals(x):return [[float(a),float(b)] for a,b in zip(x.min(0),x.max(0))]
def questions(g,v,match,subset):
    out=[];stats=[];totals=[];comparisons=[]
    for k in sorted({t['q'] for t in g},key=int):
        group=[x for x in g if x['q']==k]
        pairs=[(x,y) for x,y in itertools.combinations(group,2) if not match or x['prediction']==y['prediction']]
        if not pairs:continue
        members=sorted({x['u'] for pair in pairs for x in pair})
        clusters={t['cluster'] for t in group};assert len(clusters)==1
        states=np.array([[sgn(a-b) for a,b in zip(features(x),features(y))] for x,y in pairs],dtype=np.int16)
        outcomes=np.stack([np.sign(v[x['u']]-v[y['u']]) for x,y in pairs])
        assert states.shape==(len(pairs),5) and outcomes.shape==(len(pairs),3125)
        scores=(outcomes.T@states)/len(pairs)
        scores=np.column_stack((scores,scores[:,0]-scores[:,1],scores[:,0]-scores[:,2],scores[:,3]-scores[:,4]))
        # Check every individual completion using a separate per-pair accumulation, including ties.
        explicit=sum(np.outer(np.sign(v[x['u']].astype(float)-v[y['u']]),np.sign(np.round(np.subtract(features(x),features(y)),9)))
                       for x,y in pairs)/len(pairs)
        assert np.allclose(scores[:,:5],explicit)
        totals.append(scores)
        lengths=states.shape[0]
        raw=states[:,None,:]*outcomes[:,:,None]
        stats.append(np.stack([(raw==sign).sum(0) for sign in (-1,0,1)],axis=2))
        for j,(a,b) in enumerate(pairs):
            comparisons.append(dict(scope=subset,q=k,first=a['u'],second=b['u'],state=states[j].tolist(),
                  reference=[int(outcomes[j].min()),int(outcomes[j].max())]))
        out.append(dict(scope=subset,q=k,cluster=next(iter(clusters)),members=members,n=len(members),pairs=len(pairs),
                   ranges=dict(zip(LEVELS+MORE,intervals(scores)))))
    count=np.sum(np.stack(stats),axis=0)
    assert (count.sum(2)==sum(t['pairs'] for t in out)).all()
    low,count_hi=count.min(0),count.max(0)
    all_values=np.stack(totals)
    avg=all_values.mean(0)
    central=np.array(intervals(avg))
    edge=np.stack((all_values.min(1),all_values.max(1)),axis=2)
    # Distinct items have disjoint response slots. The envelope must agree with exhaustive enumeration.
    assert np.allclose(central,edge.mean(0))
    ids=sorted({r['cluster'] for r in out});n=len(ids)
    weights=np.random.default_rng(1218).multinomial(n,[1./n]*n,size=20000)
    per=weights[:,[ids.index(r['cluster']) for r in out]].astype('float64')
    per/=per.sum(1)[:,None]
    res=(per@edge.reshape(len(out),-1)).reshape(len(per),len(LEVELS+MORE),2)
    lower=np.quantile(res[:,:,0],.025,axis=0);upper=np.quantile(res[:,:,1],.975,axis=0)
    leave=(edge.sum(0)-edge)/(len(out)-1) if len(out)>1 else edge
    summary={}
    for j,name in enumerate(LEVELS+MORE):
        summary[name]=dict(bounds=central[j].tolist(),ci95=[float(lower[j]),float(upper[j])],
                 drop_one=[float(leave[:,j,0].min()),float(leave[:,j,1].max())])
        if j<len(LEVELS):
            summary[name]['pairs']={k:[int(low[j,i]),int(count_hi[j,i])] for i,k in enumerate(['opposite','tie','agree'])}
    nppl=sum(x['n'] for x in out)
    return out,comparisons,dict(all=len(g),used=nppl,unused=len(g)-nppl,questions=len(out),clusters=n,pairs=len(comparisons),estimates=summary)
def fmt(x):
    if abs(x[0]-x[1])<1e-9:return f'{x[0]:+.3f}'
    return f'[{x[0]:+.3f}, {x[1]:+.3f}]'
def run(out,source):
    z=load(pin(source));assert z['n']==140
    g=rows(pin(source,'samples.jsonl'))
    for x,y in zip(g,frozen(),strict=True):
        assert all(x[k]==y[k] for k in ['u','q','cluster','prediction','score','strict','choice'])
    gaps,vals,d=value_matrix(g)
    summary={};examples=[];pairs=[]
    labels=dict(all='全部',strict='严格时序',same_diagnosis='同预测诊断',both='严格时序且同预测诊断')
    names=['本人','总体','错配','本人减总体的数值','错配减总体的数值','本人方向分减总体方向分','本人方向分减错配方向分','两种增量的方向分之差']
    md=['# 局部数字更高，同题的先问相对分也更高吗？','','[分析定义](../同题连续值补充约定.md) · [逐题](samples.jsonl) · [逐配对](pairs.jsonl) · [完整结果](groups.json)','',
        '对同一道题的两人，比较本人状态的相对大小和两人各自先问减先提示的分差。方向相同记 +1，反向记 −1，平局记 0。先在题内平均，再给每道题相同权重。正数表示顺序更经常一致。计分范围为 −1 到 1，两个方向分的差可到 ±2。该量不是 Content 分差。','','保留五个缺分的全部 3,125 种补全。同一次补全在各规则间共用。区间用原始题簇配对重抽 20,000 次，种子 1218。表中留一题范围覆盖每次去掉一题后的上下端。学生对不视为独立观测。分析在看过主结果后提出，不能用来改选本轮稿件。','']
    for name,label in labels.items():
        group=[t for t in g if name not in ['strict','both'] or t['strict']]
        a,b,stat=questions(group,d,name in ['same_diagnosis','both'],name)
        summary[name]=stat;examples+=a;pairs+=b
        md+=['## '+label,'',f"{stat['all']} 人中有 {stat['used']} 人可比较，另 {stat['unused']} 人没有符合条件的同题同伴。{stat['questions']} 道题、{stat['clusters']} 簇，共 {stat['pairs']} 对。",'',
          '| 数值或对照 | 同向 / 平局 / 反向 | 方向分或差值 | 95% 区间 | 留一题范围 |','|---|---:|---:|---:|---:|']
        for k,lab in zip(LEVELS+MORE,names):
            e=stat['estimates'][k];nums='—'
            if 'pairs' in e:
                def nn(a,b):return str(a) if a==b else str(a)+'至'+str(b)
                nums=' / '.join(nn(*e['pairs'][i]) for i in ['agree','tie','opposite'])
            md.append(f"| {lab} | {nums} | {fmt(e['bounds'])} | {fmt(e['ci95'])} | {fmt(e['drop_one'])} |")
        md.append('')
    dump(out/'samples.jsonl',examples);dump(out/'pairs.jsonl',pairs)
    write(out/'groups.json',summary);text(out/'同题顺序.md','\n'.join(md)+'\n')
    write(out/'verified.json',dict(source=source,n=len(g),slots=gaps,completions=vals.shape[1],question_bootstrap=20000,seed=1218,contract=sha(CONTRACT),api=0,updates=0))
    for name,s in summary.items():print(name,s['used'],s['questions'],s['pairs'],fmt(s['estimates']['own']['bounds']),fmt(s['estimates']['own_increment']['bounds']))
