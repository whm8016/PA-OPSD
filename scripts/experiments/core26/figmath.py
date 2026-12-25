"""Recompute numeric checks on the local diagrams, after hand-transcription. No model IO."""
from . import *
from .figures import verified,ROOT
from itertools import combinations
from fractions import Fraction
from math import comb
from functools import cache
import re,sys

def triangles(lines):
    # Each segment contributes its two endpoints and all intersections with other segments.
    def minus(a,b):return (a[0]-b[0],a[1]-b[1])
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    incident=[set(line) for line in lines]
    for i,j in combinations(range(len(lines)),2):
        a,b=lines[i];c,d=lines[j];u,v=minus(b,a),minus(d,c)
        den=cross(u,v)
        if not den:continue
        s=Fraction(cross(minus(c,a),v),den)
        t=Fraction(cross(minus(c,a),u),den)
        if 0<=s<=1 and 0<=t<=1:
            pt=a[0]+s*u[0],a[1]+s*u[1]
            incident[i].add(pt);incident[j].add(pt)
    edges={frozenset((p,q)) for line in incident for p,q in combinations(line,2)}
    return sum(bool(cross(minus(q,p),minus(r,p))) and all(frozenset(b) in edges for b in combinations([p,q,r],2))
        for p,q,r in combinations(set.union(*incident),3))

def grid(w,h,blocked):
    @cache
    def ways(x,y):
        if x<0 or y<0 or (x,y) in blocked:return 0
        if not x and not y:return 1
        return ways(x-1,y)+ways(x,y-1)
    return ways(w,h)

def horizontal_choices():
    # 779: x increases only from left to right. Indices 0 and 5 are the top and bottom.
    return sum(i<=j<=k for i in (0,2,5) for j in (0,1,4,5) for k in (0,3,5))

def arithmetic():
    line=[((0,4),(x,0)) for x in (-4,-2,0,2,4)]
    line+=[((-4,0),(4,0)),((-2,2),(2,2)),((-2,2),(0,0))]
    quad=[((0,0),(1,3)),((1,3),(4,4)),((4,4),(6,0)),((6,0),(0,0)),((0,0),(4,4)),((1,3),(6,0))]
    sticks=[6,2,5,5,4,5,6,3,7,6]
    ways=[sum(sticks[int(d)] for d in str(i)) for i in range(1000)]
    # Never more than 3 digits in one of the two summands, 2 matches per digit minimum.
    feasible=[i+j for i,a in enumerate(ways) if a<=7 for j,b in enumerate(ways) if a+b==9]
    products=[(60+i)*7 for i in range(10) if 400<=(60+i)*7<500 and (60+i)*7%10==6]
    bus=[(x,43-x) for x in range(44) if x-5==3*(43-x+2)]
    assert len(bus)==1 and len(products)==1
    w=[9,6,9,5,2]
    assert sum(w)==31 and w[0]==w[2]==max(w) and w[4]==min(w) and w[1]>w[3]
    return {'2417':[24*10//20],'5002':[max(feasible),min(feasible)],'1352':[35*2//5],'188':products,
        '4138':[comb(5,2)*comb(4,2)],'3646':list(bus[0]),'2196':[180//3]*3,'2281':[10*6//2],
        '1365':[15*20],'1322':[2*(30+10+15)],'4139':[grid(2,2,{(1,1)})],
        '2815':[triangles(line)],'1114':[10*9//5],'738':[1+(400-1)%5,1+(400-1)//5],
        '1110':[2*4],'5561':[45*32//20],'5735':[400-(266-226)],'3736':[2*(15+10+6)],
        '1107':[2*4],'1332':[32-10+16],'779':[horizontal_choices()],
        '782':[grid(5,4,{(2,1),(3,1),(3,2),(4,2)})],
        '6552':[(12-3+12)*6//2],'2559':[triangles(quad)],'2436':[grid(2,2,{(2,0)})],
        '3289':[16*(16-7)//2]}
def check(tag,refs):
    master=verified(refs);calc=arithmetic()
    keys={k for k,v in master.items() if v['kind']!='N'}
    assert keys-set(calc)=={'449','1362','359'}
    source=read(ROOT/'questions.json')
    logs=[]
    for q,v in calc.items():
        a=source[q]
        gold=' '.join(a['answer'])
        if a['type']=='单选':gold=a['options'][gold]
        expected=list(map(int,re.findall(r'\d+',gold)))
        assert expected==v,(q,expected,v)
        logs.append(dict(q=q,from_drawing=v,match=expected,n=len(master[q]['people'])))
    assert 'AE' in source['1362']['options']['B'] and source['1362']['answer']==['B']
    assert '30' in source['359']['options']['D'] and source['359']['answer']==['D']
    d=R/tag;d.mkdir()
    lines(d/'values.jsonl',logs)
    supplied={q.name:sha(q) for k in ['4138','4139','779','782','2436'] for q in sorted((ROOT/'images').glob('analysis_'+k+'-image_*.png'))}
    dump(d/'verified.json',dict(numeric=len(calc),numeric_people=sum(x['n'] for x in logs),
        manual_other=['1362','359'],options_same=['449'],evidence=supplied,code=sha(__file__),
        source=sha(R/refs/'verified.json'),values=sha(d/'values.jsonl'),api=0))
    print('numeric',len(logs),'other',2,'unresolved mapping',1)
if __name__=='__main__':check(*sys.argv[1:])
