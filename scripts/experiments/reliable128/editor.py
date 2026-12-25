"""Provenance-preserving line editing. Opening comes only from a matching learner event."""
from . import *
from .cards import LABELS
from ..dk_teacher128.evidence import date,result
import difflib, re
PATCHES={
'2673': [('用同一根木条作底，面积要看另一组对边之间的垂直距离。','用同一根木条作底，高是这条底与它的对边之间的垂直距离。'),
        ('斜边的长度和现在的高相比','与底相邻的那根木条和现在的高相比')],
'1530': [('请看圈出两点附近的格子，先找一个有数字的格子，看看它还缺几条边？','请先在图中找一找有没有标0的格子，想想这个数对格子周围的边有什么限制？')],
'1936': [('请看图上有哪些表示边长相等或角是直角的标记？','请读出图上标明的边长，看看哪些边一样长，有没有直角标记？')],
'1323': [('原有边界都还在，每条实际剪开的线段都会在两侧各增加一条边。','原有边界都还在，每条实际剪开的线段在两侧各增加与它等长的边界。'),
        ('先描出一条剪开的线段，在两块纸上分别找出它对应的边，好吗？','请描出一条剪口，看看它与长方形的长还是宽相等？')],
'3252': [('如果右边括号中的符号记作x，52减去括号里的x减40，去括号后怎么写？','如果右边括号中的符号记作x，52−(x−40)去括号后怎么写？')],
'1517': [('只有一个服务者，排在前面的用时会被后面的人重复等待。','两题都只有一个服务者，第一位所用的时间也算进了每个后来者的等待时间。')],
'3817': [('把少写0的减数看成一份，先比较它和正确减数，再想想122减14相当于少了多少份？','把写错的减数看成一份，补回末尾的0后，正确的减数相当于几份？')],
'4136': [('每个路口的走法数等于从左边和上边沿路能到它的走法数之和。','起点标1，其他路口的走法数等于从左边和上边沿路能到它的走法数之和。')],
'4140': [('所以一个点的走法数来自左边和下边能走到它的点','所以除起点外，每个点的走法数来自与它连通的左边和下边的点')],
'1113': [('沿AC分成两个三角形，两条对角线互相垂直，所以这两个三角形在AC上的高加起来就是BD。','先确认两条对角线在四边形内部垂直相交。沿AC分成两个三角形，它们在AC上的高加起来就是BD。')],
'1840': [('四位数能被3整除，四个数字的和也要能被3整除。','四位数能被3整除，四个数字的和也要能被3整除。排列时千位不能为0。')],
}
def change_teacher(t):
    s=t['T2']
    edits=[]
    for old,new in PATCHES.get(t['q'],[]):
        if old in s:
            edits.append([old,new])
            s=s.replace(old,new)
    if t['link']:
        p=t['link']
        old='可说“'+p['sentence']+'”'
        assert old in s
        new='可回顾的题意为“'+LABELS[p['old']]+'”。'
        s=s.replace(old,new)
    return s,edits

def opening(t):
    p=t['link']
    if not p:return ''
    assert p['record'] in t['history'] and date(p['record'])<date(t['header'])
    assert p['record'].startswith('['+p['old']+']\n')
    assert result(p['record'])==p['result']
    phrase='答对了' if p['result']=='正确' else '没答对'
    label=LABELS[p['old']]
    return [p['sentence'],f'之前那道“{label}”的题，你{phrase}。',f'你做过一道关于“{label}”的题，当时{phrase}。',f'“{label}”这道题你以前做过，那次{phrase}。'][t['i']%4]

def edits(a,b):
    return [dict(op=k,start=i,end=j,old=a[i:j],new=b[m:n]) for k,i,j,m,n in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if k!='equal']

def review_map():
    out={}
    for p in sorted(SRC.glob('review*.tsv')):
        for s in p.read_text('utf8').splitlines():
            n,flags,why,body=s.strip().split('|')
            assert int(n) not in out and flags and all(x in '-HPSMVAI' for x in flags)
            out[int(n)]=dict(flags=flags.strip('-'),why=why,body=body)
    return out
