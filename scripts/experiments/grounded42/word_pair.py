"""Compare an already registered mathematical alternative at the original generation prefix."""
import math
from pathlib import Path
from collections import Counter
from statistics import mean

import numpy as np
from . import R, SRC, TEACHER, rows, read, dump, sha, lines, fixture, qid
from . import math_word
from .compare import contrast
from ..tutor_harness20.design import encode

PLAN=R/'同一前文的正误候选.md'
HERE=R/'wordpairprep01'
OLD=R/'probe_fit01'
GROUPS=math_word.KEYS
NAMES=('probe_smoke04','probe_fit04')
SOURCE=math_word.DECK
PREVIOUS={math_word.STAGE/'locked.json':'484e80244b609e811e2d5d18b25a7836e2edb500b14dabf58b5c3d0661193cb7',
 R/'wordread01/verified.json':'ddddfdf0a5acd138f85a431da0449ec21d8d693564e36d91ab5e2373ffbd8f54',
 R/'wordcheck01/verified.json':'ba5b40f773366bd77a0c5924d0cf88d6fe423b4559a46ea3039afe95449667d3',
 OLD/'verified.json':'0df94748be3aa99a2bfaf3bf130ab35625f15aeab28064270203d44d83cff76e'}


def tapes(u,t):
    a=t['sample']
    b=list(a)
    if u['flag']=='N':
        assert u['position']==0
        j=0
    else:
        j=u['position']-1
        assert 0<=j<len(a)==u['kl_length'] and a[j]==u['token']!=u['other']
        b[j]=u['other']
    return dict(i=t['i'],id=t['id'],sample=a,target=b,focus=dict(sample=j,target=j),
                prompts={k:t['prompts'][k] for k in GROUPS})


def prepare(write=False):
    for p,h in PREVIOUS.items():assert sha(p)==h,p
    s=math_word.STAGE
    assert sha(s/'spans.jsonl')==read(s/'locked.json')['spans']
    assert sha(SRC/'math_word.py')==read(s/'locked.json')['program']
    assert sha(OLD/'result/measurements.jsonl')==read(OLD/'verified.json')['sha']
    m=rows(s/'spans.jsonl')
    assert m==math_word.prepare()
    assert sha(R/'wordread01/rows.jsonl')==read(R/'wordread01/verified.json')['rows']
    versions=[fixture(k) for k in GROUPS]
    data=[]
    for u,z,t,*v in zip(m,rows(R/'wordread01/rows.jsonl'),rows(OLD/'payload/probe.jsonl'),*versions,strict=True):
        assert all(z[k]==value for k,value in u.items())
        assert u['i']==t['i']==len(data)+1 and all(t['id']==x['id'] and qid(x)==u['q'] for x in v)
        it=tapes(u,t)
        for k,x in zip(GROUPS,v,strict=True):
            assert it['prompts'][k]==x['teacher']
            assert len(encode(x['teacher']))+len(it['sample'])<=32768
        assert all(x['public']==v[0]['public'] and x['content']==v[0]['content'] for x in v)
        data.append(it)
    assert len(data)==len(set(a['id'] for a in data))==128
    assert sum(a['target']!=a['sample'] for a in data)==93
    assert all(t['target']!=t['sample'] for t in data[:4])
    p=HERE/'probe.jsonl'
    if write:
        HERE.mkdir()
        lines(p,data)
    assert rows(p)==data
    v=dict(n=128,paired=93,unchanged=35,questions=57,conditions=list(GROUPS),
           prior={str(p):h for p,h in PREVIOUS.items()},parent=TEACHER,probe=sha(p),protocol=sha(PLAN),
           source=sha(SOURCE),program=sha(Path(__file__)),trainer=sha(SRC/'probe_gpu.py'),
           training=0,dev=0,api=0)
    if write:dump(HERE/'locked.json',v)
    assert read(HERE/'locked.json')==v
    return v


def read_pair(u,t,r):
    """Gather only at the divergence, using previous-position logits from two identical contexts."""
    a,b=t['sample'],t['target']
    x,y=r['sample'],r['target']
    n=len(a)
    j=t['focus']['sample']
    assert t['focus']['target']==j and n==len(b) and 0<=j<n
    p=len(r['prompt'])
    assert x['first']==y['first']==p-1 and x['last']==y['last']==p+n-2
    for k in ('lp','log_z','token_logit'):
        assert len(x[k])==len(y[k])==n
        assert x[k][:j]==y[k][:j]
    assert x['log_z'][j]==y['log_z'][j]
    if u['flag']=='N':
        assert u['position']==0 and a==b and x==y
        return None
    assert u['flag'] in ('C','D','E','F') and u['incorrect']==(u['flag'] in ('E','F'))
    assert j==u['position']-1 and u['kl_length']==n
    assert a[:j]==b[:j] and a[j+1:]==b[j+1:] and a[j]==u['token']!=u['other']==b[j]
    for side in (x,y):
        assert math.isclose(side['lp'][j],side['token_logit'][j]-side['log_z'][j],abs_tol=1e-4)
    assert math.isclose(x['lp'][j]-y['lp'][j],x['token_logit'][j]-y['token_logit'][j],abs_tol=1.e-5)
    plus,minus=(y,x) if u['incorrect'] else (x,y)
    good,bad=[math.exp(v['lp'][j]) for v in (plus,minus)]
    assert good>=0 and bad>=0 and good+bad<=1+1.e-6
    return dict(correct=good,wrong=bad,other=1.-good-bad,margin=good-bad,
                log_odds=plus['lp'][j]-minus['lp'][j],index=p-1+j)


def stats(a):
    if not a:return dict(n=0)
    qs=[u['q'] for u in a]
    r=dict(n=len(a),q=len(set(qs)),raw={},pairs={})
    for k in GROUPS:
        out={p:mean(u[k][p] for u in a) for p in ('correct','wrong','other','margin')}
        out.update(positive=sum(u[k]['margin']>0 for u in a),negative=sum(u[k]['margin']<0 for u in a),
                   tied=sum(u[k]['margin']==0 for u in a),majority=sum(u[k]['correct']>.5 for u in a))
        assert out['positive']+out['negative']+out['tied']==r['n']
        r['raw'][k]=out
    for new,old in [('math','clean'),('state','math')]:
        x,y=[np.array([v[k]['margin'] for v in a]) for k in (new,old)]
        res=contrast(x,y,qs) if r['q']>1 else dict(mean=float(np.mean(x-y)),ci=None)
        res['flips']={s:sum(int((i>0)-(i<0)==left and (j>0)-(j<0)==right)
                              for i,j in zip(y.tolist(),x.tolist(),strict=True))
                      for s,left,right in [('repair',-1,1),('break',1,-1),('keep_right',1,1),('keep_wrong',-1,-1)]}
        res['flips']['has_tie']=int(np.sum((x==0)|(y==0)))
        assert sum(res['flips'].values())==r['n']
        r['pairs'][new+'-'+old]=res
    return r


def summarize(obs):
    assert Counter(u['flag'] for u in obs)==dict(C=27,D=50,E=7,F=9,N=35)
    groups={}
    for flags in ('CDEF','CD','EF','CE','DF','C','D','E','F'):
        a=[u for u in obs if u['flag'] in flags]
        groups[flags]=stats(a)
        for suffix,keep in [('image',lambda u:u['image']),('text',lambda u:not u['image']),
                            ('without32',lambda u:u['i']!=32)]:
            groups[flags+'_'+suffix]=stats([u for u in a if keep(u)])
    return groups
