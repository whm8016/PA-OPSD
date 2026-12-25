"""Paired descriptive checks on questions. No new selection, no second judge."""
from .common import *
from .structure import ARMS,config
from .state_release import package
import numpy as np
import itertools
def mark(x):
    c=x['label'];a=x['plan'][0]
    assert a in 'AH'
    parts=x['condition'].split('_');assert len(parts)==2 and parts[1]==a and parts[0] in ARMS
    match=c['action']==a
    useful=match and x['guard']=='keep' and not any(c[k] for k in ('trace','leak','repeat'))
    passing=useful and (c['math']=='M' or a=='A' and c['math']=='Z')
    return dict(u=x['u'],q=x['q'],arm=parts[0],action=a,image=x['image'],review=c['j'],code=c['code'],ticket=x['body_hash'],
        achieved=int(match),kept=int(x['guard']=='keep'),pass_main=int(passing),pass_M=int(useful and c['math']=='M'),**{
            k:int(c['math']==k) for k in 'MEZU'},**{k:int(c[k]) for k in ('leak','trace','repeat','clarify')})
FIELDS=['pass_main','pass_M','achieved','kept','M','E','Z','U','leak','trace','repeat','clarify']
def counts(g):
    assert len(g)==sum(t[k] for t in g for k in 'MEZU')
    return dict(n=len(g),**{k:sum(t[k] for t in g) for k in FIELDS})
def difference(g,k,arm,b,actions):
    v=np.array([sum(row[arm][a][k]-row[b][a][k] for a in actions) for row in g])
    n=len(v);assert 1<=n<=14
    vals=v/len(actions)
    z=np.random.default_rng(1218).integers(n,size=(50000,n))
    bound=np.quantile(vals[z].mean(axis=1),[.025,.975])
    d=Counter({0:1})
    for a in v.tolist():
        nxt=Counter()
        for r,j in d.items():
            nxt[r+a]+=j;nxt[r-a]+=j
        d=nxt
    assert sum(d.values())==2**n
    return dict(n=n,actions=actions,net=int(sum(v)),rate=float(vals.mean()),better=int((v>0).sum()),worse=int((v<0).sum()),
       tie=int((v==0).sum()),ci95=bound.tolist(),flip_two_sided=sum(w for a,w in d.items() if abs(a)>=abs(v.sum()))/2**n)
def run(out,revealed,gate):
    info=load(pin(revealed,root=NEW));assert len(info['sources'])==1
    stage=info['sources'][0];m=load(pin(stage,root=NEW))
    assert m['design']==config() and m['split']=='dev' and m['gate']==gate and m['extension']=='structure'
    raw=rows(pin(revealed,'samples.jsonl',NEW))
    data=[mark(x) for x in raw];dump(out/'samples.jsonl',data)
    assert len(data)==152 and len({x['u'] for x in data})==19
    g=defaultdict(lambda:defaultdict(dict));byu={}
    for t in data:
        u=t['u'];q=t['q'];a=t['arm'];act=t['action']
        assert byu.setdefault(u,q)==q
        row={k:v for k,v in t.items() if k!='u'}
        assert g[q][a].setdefault(act,row)==row
    assert len(g)==14
    for q,p in g.items():
        assert set(p)==set(ARMS)
        for a in p:assert set(p[a])==set('AH')
    dump(out/'questions.jsonl',[dict(q=q,conditions=z) for q,z in sorted(g.items())])
    summary={}
    for scope,qs in [('all',list(g)),('no_image',[q for q in g if not g[q]['plain']['A']['image']])]:
        z={}
        for act in ('AH','A','H'):
            stats={b:counts([g[q][b][a] for q in qs for a in act]) for b in ARMS}
            pairs={b+'_minus_'+a:{k:difference([g[q] for q in qs],k,b,a,act) for k in ['pass_main','pass_M','E','M']}
                    for a,b in itertools.combinations(ARMS,2)}
            z[act]=dict(counts=stats,deltas=pairs)
        summary[scope]=z
    by={t['u']:t for t in frozen()}
    selections=[]
    for u,q in sorted(byu.items()):
        who=by[u];assert who['q']==q
        chosen={k:('A' if who['choice'][k]=='ask' else 'H') for k in RULES}
        chosen.update(ask='A',hint='H')
        for b in ARMS:
            selections.append(dict(u=u,q=q,arm=b,strict=who['strict'],pick=chosen,selection={k:g[q][b][v] for k,v in chosen.items()}))
    dump(out/'selection.jsonl',selections)
    policy={}
    for b in ARMS:
        z=[t for t in selections if t['arm']==b]
        sums={}
        for key in ['own','total','other','ask','hint']:
            p=[(r['selection']['own'],r['selection'][key]) for r in z]
            delta=[x['pass_main']-y['pass_main'] for x,y in p]
            sums[key]=dict(**counts([y for x,y in p]),change=sum(x['action']!=y['action'] for x,y in p),
                           body_change=sum(x['ticket']!=y['ticket'] for x,y in p),
                           better=delta.count(1),worse=delta.count(-1),tie=delta.count(0),net_own=sum(delta))
        policy[b]=sums
    summary['selection']=policy
    rows_q=[]
    for q in sorted(g,key=int):
        row=dict(q=q,op=package()[1].get_item(q)['math']['op'])
        row['records']={a:[t for t in g[q][a].values()] for a in ARMS}
        rows_q.append(row)
    summary['family']={op:{a:counts([v for x in rows_q if x['op']==op for v in x['records'][a]]) for a in ARMS}
                       for op in sorted(set(x['op'] for x in rows_q))}
    write(out/'groups.json',summary)
    def cell(z):
        return str(z['code'])+('✓' if z['pass_main'] else '×')+' ('+str(z['review'])+')'
    t=['# 同一动作下的正文配对结果','',
       '按原题、通用提醒、量的角色、完整结构顺序排列。同名题跨学生复用。括号是揭盲前的编号。✓ 表示满足约定的动作和基本检查，× 表示至少一项不满足。此页没有调用 Content。','',
       '首位 A 留一步，H 交代关系，N 未落在可判定的数学决定上。第二位 M 有依据，E 明确错误，Z 没有新判断，U 无法确认。附加字母 L 报结果，R 重复，T 无依据归因，Q 只澄清。','',
       '|题号|指定动作|原题|通用|角色|结构|','|---:|---|---|---|---|---|']
    for row in rows_q:
        q=row['q']
        for a in 'AH':
            t.append('|'+q+'|'+a+'|'+'|'.join(cell(g[q][arm][a]) for arm in ARMS)+'|')
    t+=['','## 原文与记录','']
    for j,x in enumerate(sorted(raw,key=lambda y:y['label']['j'])):
        c=x['label']
        if j and c['j']==prev:continue
        prev=c['j'];t+=['### '+str(c['j'])+' · 题 '+x['q']+' · '+c['code'],'',x['math'].replace('\n',' '),'',c['note'],'']
    text(out/'逐题读出.md','\n'.join(t))
    prim=summary['all']['AH']['deltas']['structure_minus_neutral']['pass_main']
    write(out/'verified.json',dict(primary=prim,n=19,qs=14,without_image=13,arms=list(ARMS),
        total=len(data),unique_inputs=m['unique'],unique_body=info['unique'],stage=stage,revealed=revealed,
        choices=sha(C/'dev_policy.jsonl'),boot=50000,seed=1218,flips=2**14,api=0,updates=0))
    print('primary',prim);print(summary['all']['AH']['counts'])
