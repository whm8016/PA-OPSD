"""Outcome-aware OPD. Use the fixed continuation for credit only, never as student input."""
import ast
import re
import unicodedata
from fractions import Fraction

import torch


def simplify(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text).replace('−', '-').replace('×', '*').replace('÷', '/'))


def compute(expr):
    """Small exact arithmetic grammar. Neither code evaluation nor name lookup."""
    text=simplify(expr)
    if not re.fullmatch(r'[0-9().+\-*/]{1,64}',text) or '//' in text or '**' in text:
        raise ValueError
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            return Fraction(str(node.value))
        if not isinstance(node,ast.BinOp):
            raise ValueError
        a,b=visit(node.left),visit(node.right)
        if isinstance(node.op,ast.Add):return a+b
        if isinstance(node.op,ast.Sub):return a-b
        if isinstance(node.op,ast.Mult):return a*b
        if isinstance(node.op,ast.Div):return a/b
        raise ValueError
    return visit(ast.parse(text,mode='eval').body)


def values(text):
    lines=text.strip().splitlines()
    if len(lines)!=2:return [None,None]
    result=[]
    for tag,s in zip(('旧题','本题'),lines,strict=True):
        v=None
        if s.startswith((tag+'：',tag+':')):
            t=s[3:]
            try:
                if len(re.findall(r'\d+(?:\.\d+)?',simplify(t)))>=2:v=compute(t)
            except (ValueError,ArithmeticError,SyntaxError,OverflowError):pass
        result.append(v)
    return result


def corrections(text,targets,alternates):
    """Flag a fix or a damaging edit only when both arithmetic executions are defined."""
    original=values(text)
    result=[]
    for alternative in alternates:
        new=values(alternative)
        moved=[j for j in range(2) if new[j]!=original[j]]
        r=0
        if len(moved)==1:
            j=moved[0]
            if original[j] is not None and new[j] is not None:
                r=int(new[j]==targets[j])-int(original[j]==targets[j])
        result.append(r)
    return result


@torch.no_grad()
def adjust(p,tokens,tok,ref,shuffle=None):
    """Keep teacher mass on edits that fix the arithmetic. Discount those that break it."""
    decode=lambda seq:tok.decode(seq,skip_special_tokens=True)
    targets=values(decode(ref))
    assert None not in targets and p.shape[0]==len(tokens)
    prob,ids=p.topk(8,dim=1)
    candidates=[];ix=[]
    for j,(opts,mass) in enumerate(zip(ids.tolist(),prob.tolist(),strict=True)):
        for alt,pr in zip(opts,mass,strict=True):
            if pr<.001 or alt==tokens[j]:continue
            q=tokens.copy();q[j]=alt
            candidates.append(decode(q));ix.append((j,alt))
    flags=corrections(decode(tokens),targets,candidates)
    raw=p.clone()
    for (j,k),flag in zip(ix,flags,strict=True):
        if flag:raw[j,k]*=8. if flag>0 else .125
    y=raw/raw.sum(dim=1,keepdim=True)
    mass=.5*(p-y).abs().sum(dim=1)
    if shuffle is not None:
        # Label-free noise control: permute edit labels within the same draft.
        import random
        noise=flags.copy()
        random.Random(shuffle).shuffle(noise)
        raw=p.clone()
        for (j,k),flag in zip(ix,noise,strict=True):
            if flag:raw[j,k]*=8. if flag>0 else .125
        y=raw/raw.sum(dim=1,keepdim=True)
        mass=.5*(p-y).abs().sum(dim=1)
    assert torch.allclose(y.sum(-1),torch.ones_like(mass),atol=1e-5)
    return y,dict(fix=flags.count(1),veto=flags.count(-1),tested=len(ix),shift=mass.tolist(),
        edits=[[j,k,f] for (j,k),f in zip(ix,flags) if f])
