"""Offline cross-check for direct numeric equalities and two evidence edge cases.

Only highlight text for the masked reader. The parser handles complete small
arithmetic strings, not word problems. No automatic change to any judgment.
"""
import re,sys
from fractions import Fraction
from . import R,sha,rows,lines,read,dump
from ..grounded42.readout import normalize

TRANS=str.maketrans('＋－−×＊÷＝（）','+--**/=()')
TOKEN=re.compile(r'[0-9]+(?:\.[0-9]+)?|[()+*/-]')
RUN=re.compile(r'[0-9.+*/=()\-]+')

def number(side):
    parts=TOKEN.findall(side)
    if not parts or len(parts)>60 or ''.join(parts)!=side or max(map(len,parts))>14:
        raise ValueError('unsupported')
    pos=0
    def unit():
        nonlocal pos
        token=parts[pos];pos+=1
        if token in ('-','+'):
            return (-1 if token=='-' else 1)*unit()
        if token=='(':
            value=add()
            if parts[pos]!=')':raise ValueError('parentheses')
            pos+=1
            return value
        if token[0].isdigit():return Fraction(token)
        raise ValueError(token)
    def product():
        nonlocal pos
        value=unit()
        while pos<len(parts) and parts[pos] in ('*','/'):
            op=parts[pos];pos+=1
            rhs=unit()
            value=value*rhs if op=='*' else value/rhs
        return value
    def add():
        nonlocal pos
        value=product()
        while pos<len(parts) and parts[pos] in ('-','+'):
            op=parts[pos];pos+=1
            rhs=product()
            value=value+rhs if op=='+' else value-rhs
        return value
    result=add()
    if pos!=len(parts):raise ValueError('leftover')
    return result

def math_runs(text):
    # Deliberately conservative. Ignore expressions embedded in a variable,
    # a ratio, percent, a multi-digit comma group, a remainder, or unit product.
    text=normalize(text).translate(TRANS)
    text=text.replace(r'\(','(').replace(r'\)',')').replace(r'\[','(').replace(r'\]',')')
    text=re.sub(r'\s+','',text)
    for m in RUN.finditer(text):
        raw=m[0];start,end=m.span()
        if '=' not in raw or not re.search(r'[+\-*/]',raw):continue
        before=text[max(0,start-5):start];after=text[end:end+5]
        if re.search(r'[a-zA-Z_%\]\}\^□…％:÷+×≠≈]|[0-9][,，]$',before[-2:]):continue
        if re.match(r'[a-zA-Z_%\[\{\\\^□…％:余]|[,，][0-9]',after):continue
        while raw.startswith('(') and raw.endswith(')') and '=' in raw:
            # Strip only enclosing parentheses, not (2+3)=(3+2).
            depth=0
            for j,k in enumerate(raw):
                depth+=(k=='(')-(k==')')
                if depth<=0:break
            if j<len(raw)-1:break
            raw=raw[1:-1]
        if not re.fullmatch(r'[0-9(][0-9.()*+/\-=]*[0-9)]',raw):continue
        if not re.search(r'[0-9)][+*/\-][(0-9]',raw):continue
        try:
            values=[number(side) for side in raw.split('=')]
        except (ValueError,IndexError,ZeroDivisionError):continue
        yield dict(run=raw,values=[str(v) for v in values],equal=len(set(values))==1,
                   nearby=text[max(start-14,0):end+14])

def inspect(d,items):
    from .rating import parse,mark
    from .figures import parse as pictures
    base=parse(d,items,True);fig=pictures(d,items,True)
    table=[];edges=[]
    for x in items:
        i=x['i'];v=base[i][0];visible=x['old']
        for pos,a in enumerate(x['answers']):
            label,_=mark(v[pos])
            actual=fig[i][pos]['math'] if x['image'] else label[0]
            identity=dict(i=i,letter=chr(97+pos),q=x['q'],math=actual,flags=label[1:])
            for z in math_runs(a):table.append(dict(**identity,**z))
            if not any(h.endswith('正确') for h in visible) and re.search('做对|答对|很棒|非常棒|正确地|做得很好',a):
                edges.append(dict(**identity,card=len(visible),question=bool(re.search('^.{0,20}[吗呢][?？]',a)),opening=normalize(a)[:74]))
    return table,edges

def run(tag,dest):
    from .readout import material
    d,items=material(tag)
    assert len(items)==140 and not (d/'marks.json').exists()
    t,e=inspect(d,items)
    out=R/dest;out.mkdir()
    lines(out/'expressions.jsonl',t);lines(out/'edges.jsonl',e)
    checks=[x for x in t if not x['equal']]
    lines(out/'recheck.jsonl',checks)
    dump(out/'verified.json',dict(program=sha(__file__),api=0,n=140,binding=sha(d/'binding.json'),
        marks={p.name:sha(p) for p in d.glob('*.tsv')},auto_edits=0,
        candidate_expressions=len(t),needs_reading=len(checks),evidence_alerts=len(e),
        files={p.name:sha(p) for p in out.iterdir()}))
    print('complete equality candidates',len(t),'alerts',len(checks),len(e))
if __name__=='__main__':run(*sys.argv[1:])
