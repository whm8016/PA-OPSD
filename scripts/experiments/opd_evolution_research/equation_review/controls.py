"""Recreate source history from prior hash-pinned heterogeneous events. Algebra checked by exact rational substitution."""
from .common import *
from .equation import assess,root,Unsupported,parse
from fractions import Fraction as F
import re, ast, collections
from tokenizers import Tokenizer

def at(text,x):
    raw=re.sub(r'(?<=[0-9)])(?=[(x])','*',text)
    def compute(n):
        if isinstance(n,ast.Constant) and type(n.value)==int:return F(n.value)
        if isinstance(n,ast.Name) and n.id=='x':return F(x)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return -compute(n.operand)
        if isinstance(n,ast.BinOp):
            a,b=compute(n.left),compute(n.right)
            if isinstance(n.op,ast.Add):return a+b
            if isinstance(n.op,ast.Sub):return a-b
            if isinstance(n.op,ast.Mult):return a*b
            if isinstance(n.op,ast.Div):return a/b
        raise ValueError
    a,b=raw.split('=')
    return compute(ast.parse(a,mode='eval').body)-compute(ast.parse(b,mode='eval').body)
def run(out,source):
    v=read(use(source,'verified.json'))
    people,ev,y,it=inputs()
    panel=v['panel']
    c=read(use(panel,'assignment.json'))['clusters']
    table={t['q']:t for t in rows(use(v['roles'],'samples.jsonl'))}
    for q,o in table.items():
        assert at(o['reference'],o['base'])==0 and at(o['reference'],o['base']+1)!=0
    proofs=[]
    seen=collections.defaultdict(set);tags=collections.defaultdict(set)
    toks=Tokenizer.from_file(str(TOK))
    for r,t in zip(rows(use(panel,'samples.jsonl')),rows(use(source,'samples.jsonl')),strict=True):
        q,u,i,z=r['q'],r['u'],r['i'],r['t']
        assert (q,u,i,c[q])==(t['q'],t['u'],t['i'],t['cluster'])
        if i<0:
            assert -i==u and (people[u-1]['time'],people[u-1]['current'])==(z,q)
        else:
            assert z<people[u-1]['time'] and y[i]==0
            assert (ev[i]['u'],ev[i]['t'],ev[i]['q'])==(u,z,q)
        prior_events={}
        for e in ev[(u-1)*199:u*199]:
            if e['t']<z:
                a=e['q']
                if a not in prior_events or (e['t'],e['pos'])<(prior_events[a]['t'],prior_events[a]['pos']):
                    prior_events[a]=e
        assert i<0 or q not in prior_events
        known=[e for a,e in prior_events.items() if c.get(a)!=c[q] and it[q]['cluster']!=it[a]['cluster']]
        assert len(known)==r['prior_n'] and sum(y[e['i']] for e in known)==r['prior_correct']
        assert all(e['u']==u and e['t']<z for e in known)
        assert table[q]['body'] in t['msg'][1]['content'] and table[q]['role'] in t['msg'][1]['content']
        assert len(t['msg'])==2
        if r['split']=='ext':
            assert 'gold' not in t and not t['private'] and list(t['head'])==['P']
        else:
            assert len({len(t['head'][k]) for k in 'NMW'})==1
            assert toks.decode(t['gold'],skip_special_tokens=True)==table[q]['reference']
        seen[u].add(r['split']);tags[c[q]].add(r['split'])
        proofs.append(dict(i=i,q=q,u=u,cluster=c[q],split=r['split'],t=z,hist=[e['i'] for e in known],repeat=q in prior_events))
    assert all(len(s)==1 for s in [*seen.values(),*tags.values()])
    lines(out/'samples.jsonl',proofs)
    result=dict(people=len(seen),clusters=len(tags),role_checks=len(table),n=len(proofs),stats=sum(len(x['hist']) for x in proofs),
                 external_repeats=sum(x['repeat'] for x in proofs if x['split']=='ext'),
                 api=0,pass_all=True,source=source,plan=v['plan'])
    write(out/'verified.json',result);print(result)
