"""Fail closed on unsupported expressions. No eval, Python source, or symbolic parser."""
from fractions import Fraction as F
import re
import unicodedata as unicode

class Unsupported(ValueError):
    pass

def check(ok):
    if not ok:
        raise Unsupported

def clean(text):
    s=unicode.normalize('NFKC',text).strip().replace("−","-").replace("×","*").replace("÷","/").replace("X","x")
    for lhs,rhs in [(r'\times','*'),(r'\cdot','*'),(r'\div','/'),(r'\left',''),(r'\right','')]:
        s=s.replace(lhs,rhs)
    for a,b in [("$$","$$"),("$","$"),(r'\(',r'\)'),(r'\[',r'\]')]:
        if s.startswith(a) and s.endswith(b):
            s=s[len(a):-len(b)]
            break
    check(len(s)<128 and not re.search(r'\d\s+\d',s))
    return re.sub(r'\s+','',s)

def expr(s):
    tokens=re.findall(r'[0-9]+|[x()+*/-]',s)
    check(0<len(tokens)<=65 and ''.join(tokens)==s)
    i=0
    def take():
        nonlocal i
        check(i<len(tokens))
        token=tokens[i]
        i+=1
        return token
    def factor():
        t=take()
        if t=='x':
            return F(1),F(0)
        if t=='(':
            a=addition()
            check(take()==')')
            return a
        if t in ('+','-'):
            v,w=factor()
            return (-v,-w) if t=='-' else (v,w)
        check(t.isdigit() and len(t)<=7 and (len(t)==1 or t[0]!='0'))
        return F(0),F(t)
    def product():
        m,b=factor()
        while i<len(tokens) and tokens[i] not in ('+',')','-'):
            if tokens[i] in ('*','/'):
                op=take()
            else:
                check(tokens[i] in ('x','(') and (tokens[i-1].isdigit() or tokens[i-1]==')'))
                op='*'
            n,c=factor()
            if op=='*':
                check(not m or not n)
                m,b=m*c+b*n,b*c
            else:
                check(n==0 and c!=0)
                check(i>=len(tokens) or tokens[i] in ('*','/','+',')','-'))
                m,b=m/c,b/c
        return m,b
    def addition():
        m,b=product()
        while i<len(tokens) and tokens[i] in ('+','-'):
            sign=1 if take()=='+' else -1
            n,c=product()
            m,b=m+sign*n,b+sign*c
        return m,b
    pair=addition()
    check(i==len(tokens))
    return pair

def parse(s):
    s=clean(s)
    check(s.count('=')==1)
    a,b=s.split('=')
    return expr(a),expr(b)

def root(s):
    (m,b),(n,c)=parse(s)
    check(m!=n)
    return (c-b)/(m-n)

def assess(text,x):
    s=text.strip().split('\n')[0]
    r=dict(raw=s,parsed=False,correct=False,solved=False,root=None)
    try:
        (m,b),(n,c)=parse(s)
        if m==n:
            return dict(r,parsed=True,reason="identity" if b==c else "inconsistent")
        y=root(s)
        a,z=clean(s).split('=')
        # x=<arithmetic> skips modelling. Count these separately, even if arithmetically correct.
        solved=(a=='x' and 'x' not in z) or (z=='x' and 'x' not in a)
        return dict(r,parsed=True,correct=(x==y and not solved),solved=solved,
                    root=str(y),reason='solved' if solved else ('ok' if y==x else 'wrong'))
    except Unsupported:
        return dict(r,reason='unparsed')
