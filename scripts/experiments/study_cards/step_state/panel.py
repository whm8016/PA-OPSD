"""Reconstruct the three-action task from real failed attempts, not generated learner responses."""
from collections import Counter,defaultdict
import re,hashlib
from .stream import full_data,grams
from .io import rows,write,lines,read,sha,use
from . import DIR
KINDS={'S':1,'D':2,'allocation':3}
DROP={'geometry','branch','scope','group','chain','partial','place','rate'}
EXCLUDE=set("103 1094 1338 2278 3494 3637 3638 1331 1979 2342 1158 645 644 1491 662 613".split())
def h(s):return int(hashlib.sha256(('step-action1218/'+str(s)).encode()).hexdigest(),16)

def body(s):
    return re.sub(r'[\u200b\u200d]|(\[图\])','',s).strip()

def components(it,Q):
    # Keep all pre-existing clusters and union additional near matches, independently of outcomes.
    qs=sorted(Q,key=int);d={q:q for q in qs}
    def find(q):
        while q!=d[q]:q=d[q]
        return q
    def normalize(s):
        text=re.sub(r'小[一-龥]|[0-9]+|[甲乙丙丁]|[a-zA-Z]','_',body(s))
        return re.sub(r'[^\w\u4e00-\u9fff]','',text)
    g={q:grams(normalize(it[q]['body'])) for q in qs}
    for j,q in enumerate(qs):
        for r in qs[:j]:
            a,b=g[q],g[r]
            if it[q]['cluster']==it[r]['cluster'] or len(a&b)>=.62*len(a|b):
                d[find(q)]=find(r)
    return {q:find(q) for q in qs}

def select(it,qm):
    raw={q:r for q,r in qm.items() if r['operation'] in KINDS and not DROP.intersection(r['flags'])
         and q not in EXCLUDE and r['coefficients'][2]>0}
    clusters=components(it,raw)
    return {q:dict(x,cluster=clusters[q],held=h('question'+clusters[q])%10<4) for q,x in raw.items()}

def example(ev,person,idx,it,Q):
    e=ev[idx] if idx>=0 else dict(q=person['current'],t=person['time'],first=True,u=person['u'],i=-person['u'])
    q,t=e['q'],e['t']
    if not e['first'] or q not in Q:return 'outside'
    if Q[q]['held']!=(person['u']>420):return 'cross'
    if any(x['q']==q for x in ev if x['t']<t):return 'repeat'
    hist=[x for x in ev if x['t']<t and x['q']!=q]
    unique=Counter(x['q'] for x in hist)
    candidates=[x for x in hist if x['q'] in Q and unique[x['q']]==1 and
                Q[x['q']]['held']==Q[q]['held'] and Q[q]['cluster']!=Q[x['q']]['cluster']]
    if len(candidates)<2:return 'no_history'
    ans=[]
    tq=set(it[q]['tags']);g=grams(body(it[q]['body']))
    def similarity(x):
        old=it[x['q']]
        k=set(old['tags']);other=grams(body(old['body']))
        return (len(tq&k)/len(tq|k)+len(g&other)/max(1,len(g|other)),x['t'],h(x['q']))
    for x in sorted(candidates,key=similarity,reverse=True):
        if ans and Q[x['q']]['cluster']==Q[ans[0]['q']]['cluster']:continue
        ans.append(x)
        if len(ans)==2:break
    if len(ans)!=2:return 'duplicate'
    if h('order'+str(e['i']))%2:ans.reverse()
    return dict(u=e['u'],q=q,t=t,i=e['i'],current=idx<0,old=[x['i'] for x in ans],cluster=Q[q]['cluster'])

def assign(u):
    if u>560:return 'dev'
    if u>420:return 'stage'
    k=h('person'+str(u))%10
    return 'pilot' if k<2 else ('discover' if k==2 else 'validate' if k==3 else 'fit')

def run(out):
    ev,y,p,it,_=full_data(True)
    declared={x['q']:x for x in rows(use('algebra02','samples.jsonl')) if x['active'] and not x['aux']}
    Q=select(it,declared)
    lines(out/'math.jsonl',[dict(q=q,cluster=r['cluster'],held=r['held'],operation=r['operation'],
         body=body(it[q]['body']),equation=r['equation']) for q,r in Q.items()])
    unfiltered=[];skip=Counter();keep=[]
    for person in p:
        u=person['u']
        group=assign(u)
        hist=ev[(u-1)*199:u*199]
        for j in range(-1,199):
            if j>=0 and y[hist[j]['i']]:continue
            x=example(hist,person,j,it,Q)
            if type(x)==str:
                skip[group+'/'+x]+=1
                continue
            a=KINDS[Q[x['q']]['operation']]
            qs=[x['q']]+[ev[i]['q'] for i in x['old']]
            assert len({Q[q]['cluster'] for q in qs})==3
            signs=[int(y[i]) for i in x['old']]
            b,c=[(1 if r else 2) if KINDS[Q[q]['operation']]==a else 0 for r,q in zip(signs,qs[1:])]
            item=dict(**x,part=group,qs=qs,order='hash',
                text=[body(it[q]['body']) for q in qs],eq=[Q[q]['equation'] for q in qs],
                correct=signs,code=str(a)+str(b)+str(c))
            unfiltered.append(item)
    info={}
    for group in ['fit','discover','validate','pilot','stage','dev']:
        pool=[a for a in unfiltered if a['part']==group]
        panel=[];seen=Counter()
        for e in sorted(pool,key=lambda x:(not x['current'],h('select'+str(x['i'])))):
            if seen[e['u']]>=2:continue
            seen[e['u']]+=1
            panel.append(e)
        keep+=panel
        info[group]=dict(eligible=len(pool),n=len(panel),people=len(seen),items=len({x['q'] for x in panel}),
            clusters=len({x['cluster'] for x in panel}),current=sum(x['current'] for x in panel),
            code=Counter(x['code'] for x in panel),families=Counter(x['code'][0] for x in panel),
            mix=sum('1' in x['code'][1:] and '2' in x['code'][1:] for x in panel))
        print(group,*(v for k,v in info[group].items() if k!='code'))
    train={q for x in keep if x['u']<=420 for q in x['qs']}
    test={q for x in keep if x['u']>420 for q in x['qs']}
    assert not train&test and not {Q[q]['cluster'] for q in train}&{Q[q]['cluster'] for q in test}
    lines(out/'samples.jsonl',keep)
    lines(out/'eligible.jsonl',unfiltered)
    write(out/'checks.json',dict(n=len(Q),split=Counter('held' if v['held'] else 'fit' for v in Q.values()),
         parts=info,skip=skip,train=sorted(train,key=int),test=sorted(test,key=int),source=sha(use('algebra02','samples.jsonl'))))
