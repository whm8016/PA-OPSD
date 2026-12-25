"""Trainable public ranker. No student or item IDs used as ranking features."""
import re,math,unicodedata
from collections import Counter
import numpy as np
from scipy.special import softmax
from .aligned_rank import expanded
from .live import fields

def stem(text):
    raw=text.split('\n知识点:')[0].split('\n',1)[1]
    raw=re.sub(r'question_\d+-image_\d+','',raw).split('A:')[0][3:]
    t=unicodedata.normalize('NFKC',raw)
    t=re.sub(r'\d+(?:\.\d+)?','N',t)
    t=re.sub(r'[\s$,.，。:;(){}]','',t)
    return t

def spans(t):
    return {t[i:i+k] for k in (2,3,4) for i in range(len(t)-k+1)}

def features(r):
    # Shared-tag candidates. Repeated questions use their latest observed outcome.
    latest={a['q']:i for i,a in enumerate(r['pool']) if r['x'][i,3]}
    ix=sorted(latest.values())
    pool=[r['pool'][i] for i in ix]
    if not ix:return dict(pool=[],x=np.empty((0,0)))
    x=expanded(r['x'][ix])
    ct=stem(r['now'])
    old=[r['h'][a['pos']-1] for a in pool]
    texts=list(map(stem,old))
    tags=[set(fields(h)['concepts']) for h in old]
    extra=[]
    right=x[:,4]
    def relative(v):
        v=np.asarray(v,float)
        for mask in (np.ones(len(v)),right,1-right):
            s=v*mask
            m=s.max()
            best=(s>0)&(s==m)
            extra.extend([s/(m+.001),best, best&(np.cumsum(best[::-1])[::-1]==1)])
    for target,docs in [(set(fields(r['now'])['concepts']),tags),(spans(ct),list(map(spans,texts)))]:
        freq=Counter(t for a in docs for t in a)
        def weight(a):return math.fsum(math.log((len(docs)+2)/(freq[t]+1))+.2 for t in sorted(a))
        w=weight(target)
        sim=np.array([weight(a&target)/max(1e-6,math.sqrt(w*weight(a))) for a in docs])
        extra.extend([sim,sim*right])
        relative(sim)
    for j in [0,1,31,33]:
        relative(x[:,j])
    length=np.array([len(t) for t in texts])
    extra.extend([np.log1p(length)/5,abs(np.log1p(length)-np.log1p(len(ct))),
                  ['image_' in t for t in old],[t==ct and bool(t) for t in texts]])
    rev=np.arange(len(ix),0,-1)
    mins=1440*np.expm1(x[:,5])
    for mask in (right,1-right,x[:,17],x[:,27],x[:,3]):
        rank=np.cumsum(mask[::-1])[::-1]
        extra.extend([mask*(rank==1),mask*(rank==2),mask*(rank==3),
                      mask*np.log1p(rank)/4,mask*(mins<30),mask*(mins<1440)])
    extra.extend([1/rev,np.log1p(rev)/4,right/rev,right*np.log1p(rev)/4])
    return dict(pool=pool,x=np.column_stack((x,*extra)))

def logits(s,model):
    x=s['x']
    base=x[:,:59]@model['base']
    ext=x@model['ext']
    tree=model['tree'].decision_function(x)
    return dict(base=base,ext=ext,tree=tree,blend=.4*base+.25*ext+.35*tree)

def order(s,z):
    return [dict(q=s['pool'][j]['q'],pos=s['pool'][j]['pos'],p=float(prob[j])) for prob in [softmax(z)] for j in np.argsort(-z,kind='stable')[:5]]

def choose(s,model):
    if not s['pool']:return []
    return order(s,logits(s,model)[model['choice']])
