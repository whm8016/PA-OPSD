"""How much does a verified fact move a frozen teacher? Descriptive P0 readout."""
from . import S,R,sha,read,rows,lines,dump
from .plan import verify
from .prior import FIRST,SECOND
from .stats import paired
from statistics import mean
import sys,math

def run(tag):
    plan=verify()
    assert R==SECOND
    d=R/'probe01';s=R/'span01'
    ps=read(d/'verified.json');ss=read(s/'verified.json')
    assert ps['scores']==ss['scores']==sha(R/ps['run']/'result/scores.jsonl')
    assert ps['summary']==sha(d/'summary.json') and ss['definition']==sha(S/'spans.tsv')
    assert read(FIRST/'span01/verified.json')['definition']==ss['definition']
    reports=read(d/'summary.json')
    r=rows(d/'rows.jsonl');act=[x for x in r if x['changed']]
    assert len(r)==128 and len(act)==29 and [x['id'] for x in r]==plan['fit']
    old=rows(FIRST/'probe01/rows.jsonl');sources=rows(R/'data02/p0.jsonl');past=rows(FIRST/'data02/p0.jsonl')
    moves=[];same=[]
    for x,y,u,v in zip(r,old,sources,past,strict=True):
        assert x['id']==y['id']==u['id']==v['id']
        if u==v:
            assert x==y
            same.append(x['i']+1)
        else:moves.append(x['i']+1)
    comparison_moves=[i for i in moves if r[i-1]['changed']]
    assert comparison_moves==[39,78,80] and len(same)==116 and len(moves)==12
    f1=rows(FIRST/'p0_full01/result/scores.jsonl');f2=rows(R/'p0_full01/result/scores.jsonl')
    assert len(f1)==len(f2)==128 and all(f1[i-1]==f2[i-1] for i in same)
    claims=rows(s/'claims.jsonl')
    assert [z['i'] for z in claims]==[z['i'] for z in act]
    ind=[];summary={}
    for v in 'ABCDEF':
        old_phrase=[y['avg'][v]-y['avg']['A'] for y in claims]
        vec=[x['var'][v] for x in act]
        metric={}
        for f in ['margin','good','bad','grad']:
            X=[[j['var'][k][f] for j in act] for k in (v,'A')]
            pr=paired([t['q'] for t in act],*X)
            if v in 'CDEF':assert pr==reports['active'][v+'-A'][f]
            metric[f]=pr
        pop=paired([x['q'] for x in r],*[[t['var'][c]['margin'] for t in r] for c in (v,'A')])
        pop.pop('left');pop.pop('right')
        metric.update(all=pop,absolute=sum(t['margin']>0 for t in vec),
             gradient_favors=sum(t['grad']>0 for t in vec),
             down=sum(z< -1e-7 for z in old_phrase),up=sum(z>1e-7 for z in old_phrase),
             unchanged=sum(abs(z)<=1e-7 for z in old_phrase),average_phrases=mean(old_phrase))
        for h in 'HME':
            metric[h]=dict(n=sum(t['kind']==h for t in claims),
              lowers=sum(t['kind']==h and z< -1e-7 for t,z in zip(claims,old_phrase,strict=True)))
        summary[v]=metric
    for t,x in zip(claims,act,strict=True):
        ind.append(dict(row=t['i']+1,kind=t['kind'],q=t['q'],claim=t['claim'],
             delta_phrase=t['avg']['E']-t['avg']['A'],margin_change=x['var']['E']['margin']-x['var']['A']['margin'],
             divergent=x['split'],pieces=x['pieces']))
    out=R/tag;out.mkdir()
    lines(out/'changes.jsonl',ind)
    dump(out/'summary.json',summary)
    dump(out/'verified.json',dict(compare=sha(d/'verified.json'),phrase=sha(s/'verified.json'),
       source=sha(__file__),old=sha(FIRST/'probe01/verified.json'),api=0,
       zero_step=read(R/'p0_full01/verified.json')['steps']==0,unchanged=len(same),changed=moves,paired_changes=comparison_moves,
       first_token=sum(x['split']==0 for x in act),files={p.name:sha(p) for p in out.iterdir()}))
    print(moves,summary['E'])
if __name__=='__main__':run(sys.argv[1])
