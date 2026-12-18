"""A single new reading of exercise text and question images. These annotations never enter deployment."""
from common import *
from collections import Counter,defaultdict
import ast,csv
from fractions import Fraction as Q

def expr(text,x):
    def rec(a):
        if isinstance(a,ast.Name) and a.id=='x':return Q(x)
        if isinstance(a,ast.Constant) and type(a.value)==int:return Q(a.value)
        if isinstance(a,ast.UnaryOp) and isinstance(a.op,ast.USub):return -rec(a.operand)
        if isinstance(a,ast.BinOp):
            l,r=rec(a.left),rec(a.right)
            if isinstance(a.op,ast.Add):return l+r
            if isinstance(a.op,ast.Sub):return l-r
            if isinstance(a.op,ast.Mult):return l*r
            if isinstance(a.op,ast.Div):return l/r
        raise ValueError(text)
    return rec(ast.parse(text,mode='eval').body)

def solve(d):
    if d['constraint']=='?':return None
    a,b=d['constraint'].split('=')
    val=lambda z:expr(a,z)-expr(b,z)
    off=val(0);coef=val(1)-off
    assert coef and val(2)==off+2*coef
    base=-off/coef;assert val(base)==0 and base>0
    ys=[expr(z,base) for z in d['readout'].split(',')]
    assert all(x.denominator==1 for x in ys)
    return [int(v) for v in ys]

def run(out,folder='blind01'):
    blind=source(folder)
    items={r['q']:r for r in rows(blind/'hold.jsonl')}
    data=list(csv.DictReader((HERE/'blind_review.tsv').read_text('utf8').splitlines(),delimiter='|'))
    assert len(data)==len(items) and set(x['q'] for x in data)==set(items)
    sign(out,[HERE/'blind_review.tsv',blind/'hold.jsonl'])
    for d in data:
        assert None not in d and all(d.values())
        meta=items[d['q']]
        d.update(answers=solve(d),image=meta['image'],kind=meta['kind'],cluster=meta['cluster'])
    lines(out/'training_only.jsonl',data)
    summary=dict(n=len(data),clusters=len({r['cluster'] for r in data}),unreadable=[r['q'] for r in data if r['answers'] is None],
                 image=sum(r['image'] for r in data),seen_in_sheets_only='hold.jsonl, question_*.png',independent_human_reviewers=0,
                 method='single Codex re-reading from text and question images before looking up legacy equations for these rows')
    save(out/'summary.json',summary);print(summary)
