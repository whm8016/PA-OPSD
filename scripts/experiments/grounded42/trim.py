"""Nearest full-sentence prefix control with identical total CE token budget if feasible."""
import re,statistics
from . import inputs,fixture,sha,lines,R,SRC,rows,read
from .targets import freeze
from ..tutor_harness20.design import ids

def spans(s):
    candidates={}
    for m in re.finditer(r'[。！？?!](?:[”」）])?(?=\s*[^。，？！?!]|$)',s):
        t=s[:m.end()].rstrip()
        if not t or t.count('（')!=t.count('）') or t.count('“')!=t.count('”'):continue
        candidates[len(ids(t))+1]=t
    assert candidates,s
    return {n:t for n,t in candidates.items() if n>=32} or candidates

def choose(options,targets):
    total=sum(targets)
    dp={0:(0,[])}
    for c,g in zip(options,targets,strict=True):
        d={}
        for k,(cost,path) in dp.items():
            for n in c:
                u=k+n
                v=cost+(g-n)**2
                if u not in d or v<d[u][0]:d[u]=v,path+[n]
        dp=d
    best=min(dp,key=lambda i:(abs(i-total),dp[i][0]))
    return dp[best][1]

def main():
    a,b,dev=inputs()
    goal=[len(ids(x['content']))+1 for x in fixture('clean')]
    options=[spans(x['content']) for x in b]
    lengths=choose(options,goal)
    short=[]; details=[]
    for i,(x,c,n,g) in enumerate(zip(b,options,lengths,goal,strict=True),1):
        text=c[n]
        assert x['content'].startswith(text) and len(ids(text))+1==n
        short.append(dict(x,content=text))
        details.append(dict(i=i,id=x['id'],old=len(ids(x['content']))+1,target=g,actual=n,
                            changed=text!=x['content'],asked=bool(re.search('[?？]',text)),options=sorted(c)))
    out=R/'targets/lengths.jsonl'
    if not out.exists():lines(out,details)
    assert rows(out)==details
    freeze('trim',short,dict(source=sha(SRC/'trim.py'),protocol=sha(R/'长度补充.md'),details=sha(out),
        n_words=sum(lengths),target=sum(goal),mean_abs=statistics.mean(abs(x-y) for x,y in zip(lengths,goal)),
        changed=sum(x['changed'] for x in details),asked=sum(x['asked'] for x in details)))
if __name__=='__main__':main()
