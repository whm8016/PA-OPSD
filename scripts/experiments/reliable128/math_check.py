"""Train-only math witnesses. Images transcribed from figures01, never from a student's unobserved solution."""
from . import *
from ..grounded42.teach import META
from collections import Counter
from itertools import combinations, permutations, product
from math import comb, factorial
import re
from fractions import Fraction as Fr

def loop():
    # Boolean edges; degree at a dot is 0 or 2. Disallow subtours by explicit connectivity check.
    clues=['3.02.','..3.2','.121.','...1.','.213.']
    solutions=[]
    def walk(r,up,edges):
        for hor in product((0,1),repeat=5):
            down=tuple((u+left+right)%2 for u,left,right in zip(up,(0,)+hor,hor+(0,)))
            if any(u+left+right>2 for u,left,right in zip(up,(0,)+hor,hor+(0,))):continue
            if r==5 and any(down):continue
            if r and any(c!='.' and int(c)!=h+e+u+v for c,h,e,u,v in zip(clues[r-1],hor,edges[-1][0],up,up[1:])):continue
            if r<5:
                if any(c!='.' and not (h+u+v<=int(c)<=h+u+v+1) for c,h,u,v in zip(clues[r],hor,down,down[1:])):continue
                walk(r+1,down,edges+[(hor,down)])
            else:
                import networkx as nx
                e=edges+[(hor,down)]
                g=nx.Graph()
                for j,(hs,vs) in enumerate(e):
                    for i,t in enumerate(hs):
                        if t:g.add_edge((i,j),(i+1,j))
                    for i,t in enumerate(vs):
                        if t:g.add_edge((i,j),(i,j+1))
                if nx.is_connected(g):solutions.append(e)
    walk(0,(0,)*6,[])
    return solutions

def triangles():
    # Triangle iff three drawn straight segments intersect pairwise at three distinct points.
    pts=[(0,2),(1,0),(3,0),(4,2),(3,4),(1,4)]
    edges=[(i,(i+1)%6) for i in range(6)]+[(1,5),(2,4),(0,2),(0,4),(1,3),(3,5)]
    def vec(p,q):return (p[0]-q[0],p[1]-q[1])
    def cross(p,q):return p[0]*q[1]-p[1]*q[0]
    def intersection(a,b):
        p,p1=map(pts.__getitem__,a)
        q,q1=map(pts.__getitem__,b)
        u,v=vec(p1,p),vec(q1,q)
        if not (d:=cross(u,v)):return None
        t,s=Fr(cross(vec(q,p),v),d),Fr(cross(vec(q,p),u),d)
        if 0<=t<=1 and 0<=s<=1:return tuple(p[i]+t*u[i] for i in (0,1))
    hits=[]
    for a,b,c in combinations(edges,3):
        v={intersection(a,b),intersection(a,c),intersection(b,c)}
        if None not in v and len(v)==3:hits.append((a,b,c))
    return hits

def tents():
    trees=[(2,3),(3,5),(4,2),(4,3),(5,3)]
    def legal(p):return p not in trees and any(sum(abs(a-b) for a,b in zip(p,t))==1 for t in trees)
    solutions=[]
    for cols in set(permutations([1,3,3,4,5])):
        points=list(enumerate(cols,1))
        if all(legal(p) for p in points) and all(abs(b-a)>1 for a,b in zip(cols,cols[1:])):
            solutions.append(points)
    return sorted(solutions)

def verify():
    ans={}
    details={}
    def add(k,f,a,note,fig=''):
        assert str(k) not in ans
        ans[str(k)]=dict(q=str(k),formula=f,answer=str(a),note=note,figure=fig)
    add(448,'36÷9',36//9,'面积除以对应的底。未给图时不能直接指定AE垂直于哪条边。','E是AE在CD上的垂足。')
    x=(122-14)//9
    assert 10*x+14-x==122
    add(3817,'错减数为一份，差多出的108是九份。',[10,10*x+14,10*x],'漏写0使减数缩小，差变大。第一问也是待答题，不应代答。')
    add(5104,'固定三毛，余下三人排列。',factorial(3),'左一已定，左二才有三种选择。')
    add(1094,'原来的有向差＝−2＋2×4',-2+2*4,'给出后少2，不能把−2写成+2。')
    sol=loop()
    details['1530']=sol
    assert sol and all(s[2][0][0] for s in sol)
    add(1530,'按每格边数及顶点0或2度枚举，只留单一闭环。','有','所有符合图中条件的单圈都包含目标边。','目标边为从上数第三排最左段。左上格为3，第一排第三格为0。')
    add(2291,'17×49＋(17−1)',17*49+16,'余数在1到16之间，所求为被除数。')
    d=(2019-19)//50
    assert 19<d and 50*d+19==2019
    add(2288,'49d+19+d=2019，d=40',49*d+19,'求被除数，不能止于除数。')
    add(422,'两个人均分到正整数颗，第一人可取1至8。',len([(i,9-i) for i in range(1,9)]),'两人有区别，互换两份数量产生不同分法。若类比旧题423，单袋最多10盒，不能举1与11为合法装法。')
    add(1059,'C(4,2)×C(5,2)',comb(4,2)*comb(5,2),'按C分两段，前后段数相乘。','A到C右2上2，C到B右3上2。')
    for q in [4145,2198]:add(q,'(180−80)÷2',(180-80)//2,'给的是顶角，底角有两个。')
    flips=['A','BC','ADE','BCDE','ABCDE']
    assert [len(s) for s in flips]==[1,2,3,4,5] and set(Counter(''.join(flips)).values())=={3}
    details['1835']=flips
    add(1835,'五枚可依次翻 A、BC、ADE、BCDE、ABCDE。六枚总数21与六个奇数相加矛盾。','能，不能','五枚奇偶性相容不等于存在，仍要构造。')
    add(1350,'6×3÷2',6*3//2,'对角线垂直，面积为对角线之积的一半。','AC与BD垂直相交。')
    for q,quo,rem in [(2422,20,8),(2425,9,7)]:
        add(q,f'({rem}+1)×{quo}+{rem}',(rem+1)*quo+rem,'除数必须严格大于余数。')
    details['4169']=triangles()
    add(4169,'按三条线段两两相交且交点互异枚举。',len(details['4169']),'检查跨小区域的三角形，不能只数最小块。','六边形加六条斜线或竖线，内部中央六边形不算三角形。')
    add(1517,'五辆车按用时升序，累计完成时刻相加。',min(sum((5-i)*t for i,t in enumerate(p)) for p in permutations([6,2,8,9,5])),'加油与等待都计入，不是七辆车。')
    add(1936,'两边标成4。','等腰三角形','图中没有直角标记，不因长相推断直角。','左右两边都标4，底边未标数。')
    add(2271,'2×8',2*8,'只多两条宽，25不决定增量。')
    add(450,'5×2',5*2,'高垂直于所选底或它的平行对边。','AD标5，AE标2，AE垂直BC，AD平行BC。')
    assert all(divmod((d*4+3)*10,d*10)==(4,30) for d in range(4,500))
    add(1125,'10(4d+3)=4(10d)+30，30<10d','商4余30','商不变，余数也要乘10。')
    add(1109,'2+3，2×3',[2+3,2*3],'只买一种用加法，各选一种用乘法。')
    add(2673,'木框四边长度不变，固定底，高变小。','面积相等这项不正确','看清题目问不正确的说法。')
    add(1071,'n与17−n均不超过10。',len([n for n in range(18) if max(n,17-n)<=10]),'两个人有名字，分配有序。')
    add(1516,'(72−7)除以5得列偏移和行偏移。',[(72-7)%5+1,(72-7)//5+1,7+21*5+3],'7是第一个数。','每列五数，从上到下加一，从左到右同一行加五。')
    add(2189,'(24−6)÷2',(24-6)//2,'多出的6先拿掉。')
    add(3257,'15×(15−4)',15*(15-4),'长比宽多4，已知长。')
    add(230,'180÷30',180//30,'单位米每秒。')
    add(687,'总路程÷总时间',(12+8+4)//(12//6+8//4+4//2),'不能通常用速度算术平均代替；本例各段用时恰好相同。')
    add(5052,'人数大于5、小于10，且整除30。',[i for i in range(6,10) if 30%i==0][0],'扣掉5后不能再余5。')
    add(191,'个位0或5。',sum(n%5==0 for n in (152,430,375,504,2125)),'题目只求个数。')
    add(4140,'右3上2的路线去掉一开始连上两步的路线。',comb(5,2)-1,'每点只纳入有路连通的左、下来源。','三列两行缺左上角一格，A在左下、B在右上。')
    add(202,'检查每个数的末三位。',sum(n%8==0 for n in (6741,5232,5868,585,7579,2992,2009)),'符合的为5232、2992。')
    add(3252,'2+3(x−26)=52−(x−40)',next(i for i in range(100) if 2+3*(i-26)==52-(i-40)),'右括号前是减号，要变两项。','三个黑色方块相同。')
    add(2679,'5d+d=60',[5,60//6],'商本身就是第一小问，不能代答。')
    vs=sorted(int(''.join(ns)) for ns in permutations('01479',4) if ns[0]!='0' and int(''.join(ns))%3==0)
    add(1840,'四位数不重复，千位非零，数字和是3的倍数。',vs[4],'去掉0或9，所有合法数一起从小到大排。')
    add(4891,'19−(8+a)是11的倍数。',[a for a in range(10) if int(f'274{a}815')%11==0][0],'a在偶数位，0也是11的倍数。')
    add(775,'5x−1=6x−4',4-1,'两种都是不够，实际数小于需要数。')
    add(1323,'2(10+8)+2(10+10+8)',2*(10+8)+2*(10+10+8),'求总和，要加上原来一圈。','横剪两道，竖剪一道。')
    add(1366,'12×6÷9',12*6//9,'与BC对应的高是AE，与CD对应的高是AF。','垂直关系在文字中已给出。')
    add(1529,'每一行的帐篷合计。',sum([2,0,2,0,2,1]),'题干未说每棵树必须对应一顶帐篷，不能仅按树数推导。','行标2、0、2、0、2、1，列标2、1、1、1、1、1。')
    add(1113,'6×9÷2',6*9//2,'垂直对角线的两段高相加。','对角线在四边形内部垂直相交。')
    add(4136,'三段右行依次选择不升高的通道。',sum(i<=j<=k for i,j,k in product([0,2,4],[0,1,3,4],[0,2,4])),'只能向右或向下。','左上至右下，三列分区，中间横路错开。')
    add(2426,'7×15+6',7*15+6,'先用除数乘商。')
    for q in [2197,4143]:add(q,'180−2×80',180-2*80,'给的是底角，一共两个底角。')
    add(781,'C(9,4)−C(5,2)×C(4,2)',comb(9,4)-comb(5,2)*comb(4,2),'从总走法扣掉经过中心的走法。','右5上4，圈处在从左下出发右3上2处。文字标签有方框。')
    add(2284,'12×18',12*18,'AF与BC对应，不能乘AB。','F在BC上，AF垂直BC。')
    add(3642,'x+100=3x−8，所求为x+100。',(100+8)//2+100,'x为丁丁的卡片数，最后求牛牛。')
    d=(415-4-8-8)//5
    assert d>8 and 4*d+8+d+4+8==415
    add(1120,'(4d+8)+d+4+8=415',[415-4-8,4,8,4*d+8],'商和余数也在总和里，不能代答各小问。')
    add(1830,'同底面三点同奇偶，两面用尽三个奇数和三个偶数。',3,'每条侧棱两端奇偶不同。','两三角形底面之间有三条侧棱。')
    add(2412,'10×6',10*6,'CD与AE对应，AF是另一个方向的高。','AE垂直DC，AF垂直BC。')
    add(2527,'((8+1)×2−1)×2',((8+1)*2-1)*2,'第二次拿一半多1，第一次拿一半少1。')
    details['1531']=tents()
    assert details['1531'] and all((3,3) in v for v in details['1531'])
    add(1531,'逐行放一顶帐篷，按树、列数、不挨角筛选。','有','没有额外假设每树恰好一顶。','行标都是1，列标1、0、2、1、1。')
    add(756,'先走40米，追上需40÷4=10秒，迎面需160÷20=8秒。','薇儿','先行的5秒不能只算给一方。')
    values=[n for n in range(1,5100) if n//10+(n+5)//10==508]
    add(2807,'枚举百分位，去尾与四舍五入后十分位整数之和为508。',f'{min(values)/100:.2f}','按题面50.8，题库解析有51.8的笔误。最小值按题库允许百分位0。')
    pairs=[v for v in [5,8] if sum(sorted([v,5,8])[:2])>8]
    add(2195,'第三边依次取5和8，检验两边和。',pairs+[k+13 for k in pairs],'小到大列出两种情况。')
    return ans,details

def main(dest):
    dest=R/dest
    dest.mkdir()
    db=read(META)
    ans,details=verify()
    refs={x['q']:x for x in cases()}
    assert set(ans)==set(refs) and len(ans)==57
    choices={'448':'B','1094':'B','1530':'A','1835':'A','1350':'A','1936':'A','450':'A','1125':'C','1109':'C','2673':'B','191':'C','2284':'D','1531':'A','756':'A'}
    for k,z in ans.items():
        assert refs[k]['picture']==bool(z['figure'])
        q=db[k]
        raw=[v.replace('$','') for v in q['answer']]
        z.update(key=raw,choice=choices.get(k),evidence=q['options'].get(choices.get(k),''))
        if k in choices: z['match']=raw==[choices[k]]
        else: z['match']=','.join(raw)==z['answer'].strip('[]').replace(' ','')
    lines(dest/'results.jsonl',list(ans.values()))
    dump(dest/'witness.json',details)
    print('n',len(ans),'unmatched',[(k,v['answer'],v['key']) for k,v in ans.items() if not v['match']])
    print('logic',len(details['1530']),len(details['1531']),len(details['4169']))
    print({k:(ans[k]['answer'],ans[k]['evidence']) for k in choices})
    dump(dest/'manifest.json',dict(results=sha(dest/'results.jsonl'),program=sha(Path(__file__)),image_map=sha(R/'figures01/registry.json'),
        source=sha(META),answer_match=sum(t['match'] for t in ans.values()),n=len(ans)))
if __name__=='__main__':
    import sys
    main(sys.argv[1])
