"""Public endpoint audit. Recoverability of an existential fact vs. naming individual past facts."""
from collections import defaultdict,Counter
from .io import use,read,rows,write,lines,sha
from .stream import full_data,grams
from .panel import body,h
from .recoverability import groups
from . import ROOT

def facts(g,records,cache,y):
    sizes=Counter(cache[v['i']] for v in g)
    lo=hi=0
    for z,r in sizes.items():
        k,n=records[z]['k'],records[z]['n']
        lo+=max(0,k-n+r);hi+=min(k,r)
    target=sum(y[r['i']] for r in g)
    assert lo<=target<=hi
    candidates=[]
    for e in g:
        r=records[cache[e['i']]]
        v=dict(i=e['i'],t=e['t'],q=e['q'],n=r['n'],k=r['k'],y=y[e['i']])
        v['known']=v['k'] in (0,v['n'])
        candidates.append(v)
    head=candidates[:2]
    return dict(n=len(g),first=head,uncertain=any(not v['known'] for v in head),
       first_uncertain=bool(head) and not head[0]['known'],named=any(v['known'] for v in candidates),
       unique_hit=any(v['known'] and v['y'] for v in candidates),unique_miss=any(v['known'] and not v['y'] for v in candidates),
       real_win=int(target),lo=lo,hi=hi,maybe=lo==0<hi,can_name=sum(v['known'] for v in head))

def summary(data):
    names=['leaf','overlap','math'];summary={}
    for name in names:
        a=[r[name] for r in data];count=sum(x['n']>0 for x in a)
        summary[name]=dict(n=len(data),available=count,none=len(data)-count,selected=sum(len(x['first']) for x in a),
            both=sum(len(x['first'])==2 for x in a),ambiguous=sum(x['uncertain'] for x in a),
            top_ambiguous=sum(x['first_uncertain'] for x in a),named=sum(x['named'] for x in a),
            known_selected=sum(x['can_name'] for x in a),named_win=sum(bool(x['unique_hit']) for x in a),
            named_loss=sum(bool(x['unique_miss']) for x in a),win=sum(x['real_win']>0 for x in a),
            guaranteed=sum(x['lo']>0 for x in a),impossible=sum(x['hi']==0 and x['n']>0 for x in a),
            ambiguous_existence=sum(x['maybe'] for x in a),hidden_success=sum((x['lo']>0 and not x['unique_hit']) for x in a))
        t=summary[name];assert count==t['guaranteed']+t['impossible']+t['ambiguous_existence']
    return summary

def run(out,source):
    ev,y,people,it,qm=full_data(True)
    account,cache,decoded=groups(ev,y)
    codes={x['q']:x for x in rows(use(source,'math.jsonl'))}
    data=[]
    for r in people[420:]:
        u=r['u'];q=r['current'];t=r['time']
        text=grams(body(it[q]['body']))
        prev=[x for x in ev[(u-1)*199:u*199] if x['t']<t]
        n=Counter(x['q'] for x in prev)
        def rank(e):
            z=grams(body(it[e['q']]['body']))
            return e['t'],len(text&z)/max(len(text|z),1),h(e['q'])
        g=sorted([e for e in prev if n[e['q']]==1 and q!=e['q'] and it[q]['cluster']!=it[e['q']]['cluster']],key=rank,reverse=True)
        assert all(e['first'] for e in g)
        label=it[q]['tags']
        a=[e for e in g if it[e['q']]['tags'][-1]==label[-1]]
        b=[e for e in g if set(it[e['q']]['tags'])&set(label)]
        c=[e for e in g if q in codes and e['q'] in codes and codes[q]['operation']==codes[e['q']]['operation']
           and codes[q]['cluster']!=codes[e['q']]['cluster']]
        data.append(dict(u=u,q=q,t=t,label=label[-1],coded=q in codes,leaf=facts(a,account,cache,y),
                    overlap=facts(b,account,cache,y),math=facts(c,account,cache,y)))
    assert len(data)==280
    lines(out/'samples.jsonl',data)
    stats={}
    for k,g in [('stage',data[:140]),('dev',data[140:]),('all',data)]:
        stats[k]=dict(snapshot=summary(g),coded=sum(x['coded'] for x in g))
        print(k,len(g),[(z,t['available'],t['ambiguous'],t['ambiguous_existence']) for z,t in stats[k]['snapshot'].items()])
    write(out/'checks.json',dict(source=source,plan=sha(ROOT/'当前题证据约定.md'),metrics=stats,api=0))
