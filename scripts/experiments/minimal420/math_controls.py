"""Recheck three image problems using manually transcribed relations from the archived PNGs."""
from . import *
from itertools import combinations
from fractions import Fraction as F
from collections import Counter
import sys
def meet(a,b):
    (x,y),(u,v)=a
    (i,j),(k,l)=b
    r,s=u-x,v-y
    t,z=k-i,l-j
    det=r*z-s*t
    if not det:return None
    A=F((i-x)*z-(j-y)*t,det)
    B=F((i-x)*s-(j-y)*r,det)
    if 0<=A<=1 and 0<=B<=1:return x+A*r,y+A*s
    return None
def triangles():
    # Horizontal top and bottom, plus two triangles on alternating vertices.
    # Axis scaling changes no intersections.
    pts=[(-1,1),(1,1),(2,0),(1,-1),(-1,-1),(-2,0)]
    seg=[(pts[i],pts[(i+step)%6]) for step in [1,2] for i in range(6)]
    out=[]
    for triple in combinations(range(12),3):
        vertices={meet(seg[i],seg[j]) for i,j in combinations(triple,2)}
        if None not in vertices and len(vertices)==3:
            out.append(dict(edges=triple,outer=sum(i<6 for i in triple),vertices=[[str(x),str(y)]for x,y in sorted(vertices)]))
    return seg,out
def main(tag):
    out=D/tag;out.mkdir()
    for q in ('2284','1516','4169'):
        for f,h in Q[q]['image_sha256'].items():
            assert sha(Path('data/xes3g5m/official/XES3G5M/metadata/images')/(f+'.png'))==h
    assert Q['2284']['reference']['answer']==['D']
    area=12*18
    assert area==216 and area/20==10.8 and area/20 not in (12,18)
    col,row=divmod(72-7,5)
    at=7+5*(22-1)+(4-1)
    assert (row+1,col+1,at)==(1,14,115)
    seg,tri=triangles()
    c=Counter(t['outer'] for t in tri)
    assert c=={0:8,1:18,2:6} and len(tri)==32
    lines(out/'triangles.jsonl',tri)
    checks={120:dict(area=area,AB_height=area/20),271:dict(row=row+1,col=col+1,cell=at),420:dict(edges=seg,counts=c,total=len(tri))}
    for t in rows(D/'freeze03/audit.jsonl'):
        if t['i'] in checks:
            assert t['panel']
            checks[t['i']].update(case=t,image=Q[t['qid']]['image_sha256'])
    dump(out/'controls.json',checks)
    dump(out/'status.json',dict(controls=sha(out/'controls.json'),code=sha(Path(__file__)),api=0,training=0,rows=[120,271,420],scope='manual image transcription, not a random sample'))
if __name__=='__main__':main(sys.argv[1])
