"""Edits are scoped to the frozen 128. No answer keys, reviewer text, or controls in a payload."""
from . import *
from .editor import review_map, opening, change_teacher, edits
from .cards import LABELS
from ..dk_teacher128.evidence import date, result
import re

# Retain two links that the old rewrite used and two further, directly verified links.
ADDED={
 47:('1502','根据灯的状态判断按开关的次数','开关的题可以检查次数除以2的余数。这次要看除以8的余数。'),
 55:('1682','按灯的编号找出要按的开关','旧题有一步要找出编号是3的倍数的灯，这次要判断四位数是不是3的倍数。'),
 60:('152','数图中的平行四边形','旧题要辨认平行四边形，这次要在同一个平行四边形里给两条底分别找高。'),
 86:('2281','用垂直的两条对角线求面积','旧题里互相垂直的是对角线。这次要把底与对应的高配成一组。')
}
OMIT={
 15:'放大镜看角度不能直接支持用菱形两条对角线求面积。',
 16:'数位差、连续自然数求和与奇偶判断没有给出余数对除数的限制。',
 18:'竖式、跳荷叶和翻杯子的记录不能直接支持服务顺序与总时间的关系。',
 19:'七边形内角和、菱形面积与图中角度和不足以支持按等边与直角标记分类。',
 29:'按规律填数和星期推算没有分糖上界的约束。',
 45:'两道面积题未涉及等腰三角形顶角和底角。保留本题回忆，不推断遗忘。',
 46:'帐篷和涂格只在外观上也有网格，没有可用的有向路线计数依据。',
 70:'理发、竖式与围圈传球不提供数回的格边约束。',
 95:'两种硬币的金额差与个数差不能证明用过奇偶性，也不直接需要中点整数条件。',
 128:'面积或列方程没有给出等腰第三边的约束。'
}
def restore(t):
    i=t['i']
    if t['link']:return t
    if i in OMIT:return t
    old,label,bridge=ADDED[i]
    h,=[s for s in t['history'] if s.startswith('['+old+']\n')]
    assert result(h)=='正确' and date(h)<date(t['header'])
    sentence=f'你之前做过“{label}”这道题，那次答对了。'
    p=dict(old=old,record=h,result=result(h),sentence=sentence,bridge=bridge,selection='recheck',label=label)
    return dict(t,link=p)

def first(t):
    p=t['link']
    if not p:return ''
    if t['i'] in ADDED:
        return f'你答对过一道关于“{p["label"]}”的题。'
    return opening(t)

def write_note(t):
    z=t['T2']
    if t['i'] in ADDED:
        p=t['link']
        z=z.replace(
            '本次先从当前题入手，不强求引用历史。',
            f'学情依据：[{p["old"]}] 当次{p["result"]}。可回顾的题意为“{p["label"]}”。\n两题联系：{p["bridge"]}')
        note,_=change_teacher(dict(t,T2=z,link=None))
    else:
        note,_=change_teacher(t)
    note=note.replace('上次','旧题中').replace('旧题中量的是边线总长','旧题中求的是边线总长')
    note=note.replace('可回顾的题意为','题意为')
    if not t['link']:
        note=note.replace('本次先从当前题入手，不强求引用历史。','本题缺少能说明这一步的旧题，直接引导当前题，不编写个人经历。')
    note=note.replace('先画一条200米的线','用一条线段表示200米的路')
    note=note.replace('如果右边括号中的符号记作x，52−(x−40)去括号后怎么写？','若右边的图形代表x，52−(x−40)去括号后怎么写？')
    note=note.replace('这次已知是等腰三角形，可以先找它的两个底角。','旧题要辨认三角形类别。这次已知是等腰三角形，利用这个条件确定哪些角相等。')
    note=note.replace('请看图，请描出','请先在图上描出')
    note=note.replace('先看垂直标记。','先看图中有没有垂直标记。')
    note=note.replace('两题都要读格子图。这次看行旁的数字，','数回题里，格内数字约束周围要画的边数。这次看行旁的数字，')
    note=note.replace('都求平均速度，这回要把三段的路程与时间分别汇总。','旧题分去、回两段，这次分三段。两题都要用总路程除以总时间。')
    note=note.replace('先看上底面，一个顶点放奇数','先看上底面，假如一个顶点放奇数')
    note=note.replace('请查看图中直角标记，AE若是高，它对应的底是哪条？','请先找一找图中有没有直角标记。如果AE是高，哪条边可以与它配成一组？')
    note=note.replace('请看图，先找垂直标记，你能指出哪两条线段可以配成一组底和高吗？','先在图上确认哪些线段互相垂直。你能指出哪两条线段可以配成一组底和高吗？')
    note=note.replace('请你在图中先选一条底，再指出哪一段是它对应的高，好吗？','请在图中找出标有长度的一组底和对应的高，你是怎样确认它们对应的？')
    note=note.replace('高从垂直标记找，不能随便挑两条边相乘。','先查图中有没有垂直标记，找底到对边的垂直距离。')
    note=note.replace('每个点的走法数来自与它连通的左边和下边的点','每个点的走法数要把能沿路从左边和下边过来的走法数相加')
    note=note.replace('先把龙龙能拿的最多颗数留给他。','先让龙龙拿到最多的10块。')
    note=note.replace('旧题用菱形的两条对角线算面积','旧题给菱形的两条对角线求面积')
    note=note.replace('现在把被除数、除数同时放大','现在把被除数、除数同时扩大10倍')
    note=note.replace('只根据可见文字提问，缺少的图示让学生先确认。','图像只留有占位符，先请学生看图确认没有写在文字里的条件。')
    note=note.replace('只把预测诊断用于选提问','预测诊断仅用于选择提问方式')
    note=note.replace('高量的是一组对边之间的垂直距离','高是所选的底与它的对边之间的垂直距离')
    note=note.replace('请先在图上描出一条剪口','请先在原图上描出一条从一边到另一边的完整剪口')
    note=note.replace('用共同的底6和两段高的和9','确认交点在内部后，用共同的底6和两段高的和9')
    note=note.replace('先确认两条对角线在四边形内部垂直相交。沿AC','请学生检查两条对角线的交点是否在四边形内部。若在内部，沿AC')
    note=note.replace('两个整数的平均数是整数，它们','如果两个整数的平均数是整数，它们')
    note=note.replace('把两个结果和它们的和都乘10，和变成了508，两个相邻整数的和可能是这个偶数吗？',
                      '把两个结果都乘10，它们的和变成508。如果原先相差0.1，现在就是两个相邻的整数。两个相邻整数相加能得到508吗？')
    if t['strategy']=='Retrieval Practice':
        note=note.replace('按给定策略自然表达','先让学生回想与这一步有关的规则，等他尝试')
    return note

def refine(t,body):
    i=t['i']
    if i in ADDED:
        body=t['link']['bridge']+body
    add={
       19:'先读出图中标出的边长，再看有没有直角标记。哪些边可以确认一样长？只凭这组相等的边长，还能确定有一个角是直角吗？',
       46:'蜘蛛只能沿着图中连通的线向上或向右爬。先在A点标1，其他点只把能从左边和下边走来的路线数加起来。你能找到第一个有两条来路的点，算出那里该标几吗？',
       50:'旧题中有括号前面是减号的地方，这次也要注意变号。请先在图上看清两个括号里的符号是否相同。如果右边的符号代表x，试着把52−(x−40)写成没有括号的式子，40前面该写什么符号？',
       60:'旧题要辨认平行四边形，这次要在同一个平行四边形里给不同的底分别找高。BC作底，对应的高是AE。换成CD作底，图形的面积不变。你能找到与CD垂直的高，写出两种面积相等的式子吗？',
       40:'旧题给底和高求面积，这题反过来。现在面积是36平方厘米。先看图，AE与哪条边互相垂直？用你找到的这条边作底，想一想该怎样列式来求高。',
       64:'两题都给出了对角线互相垂直这个条件。请先看图，两条对角线的交点在四边形内部吗？如果在，沿AC分开的两个三角形都以AC为底，它们的高合起来正好是BD。怎样用6和9列式，求两个三角形的面积之和？',
       69:'理发题里只有一位理发师，这里也只有一台加油机。还记得前一位的用时会怎样影响后面的人吗？假如用时2分钟的车先加，它的2分钟除了算进自己的加油时间，还要算进几辆车的等待时间？',
       81:'旧题要判断三角形的种类。现在题目已经告诉你是等腰三角形，这个条件能帮你找到两个相等的角。请画出三角形，标出一个80°的底角。要从180°里减去几个80°，才会剩下顶角的度数？',
       86:'旧题中垂直的是两条对角线。这次求平行四边形面积，要用一组底和对应的高。题目给了三个长度，请先看图，确认线段AF和哪条边垂直。你选哪两个长度相乘？',
       112:'旧题中两人相向而行，这里还要考虑狗先跑的5秒。艾迪从后面追狗，薇儿从对面迎向狗。要比较时间，得先知道各自离狗多远。请用一条线段表示200米，标出狗先跑5秒的位置，它离两人各有多远？'
    }
    body=add.get(i,body)
    if i==62:
        body=body.replace('和数回题一样，要先看清图里的数字代表什么。','数回题里，格内的数字规定了四周要画几条边。')
    if i==108:
        body=body.replace('这次也是读格子图，但重点看左边标出的数字','数回格子里的数字告诉你四周要画几条边。这里要看左边标出的数字')
    body=body.replace('上次量的是边线总长','旧题求的是边线总长').replace('上次','旧题中')
    body=body.replace('在图上找直角标记','在图上找找有没有直角标记')
    body=body.replace('和旧题中一样','和旧题一样').replace('和旧题中相反','和旧题相反')
    body=body.replace('两个整数的平均数也是整数，它们','如果两个整数的平均数是整数，它们')
    body=body.replace('三个边要连成','三条边要连成').replace('一条剪口描一遍','一条完整的剪口从一边描到另一边')
    if t['strategy']=='Retrieval Practice':
        body=body.replace('平行四边形的面积等于底乘对应的高。','还记得平行四边形的面积和底、高有什么关系吗？')
        body=body.replace('平行四边形的面积等于底乘高，高必须垂直于底边。','还记得底和对应的高有什么位置关系吗？')
        body=body.replace('带余除法里，被除数等于除数乘商再加余数。','想一想，带余除法中怎样用除数、商和余数表示被除数？')
        body=body.replace('等腰三角形两个底角相等，三个内角总和是180°。','还记得两个底角有什么关系、三个内角的和是多少度吗？')
        body=body.replace('先别急着平分。三角形三个内角一共180°，','还记得三角形三个内角的和吗？')
        body=body.replace('菱形两条对角线互相垂直，这是求面积的关键。','菱形的两条对角线互相垂直，想想三角形的面积公式。')
    if not t['picture'] and '图上' in body and '画' not in body:
        raise ValueError((i,body))
    return body

def draft():
    comments=review_map()
    ds=rows(R/'desk01/initial.jsonl')
    gen=rows(R/'blind1/authored.jsonl')
    result=[]
    for raw,d,g in zip(cases(),ds,gen,strict=True):
        i=raw['i']
        assert i==d['i']==g['i']
        t=restore(raw)
        note=write_note(t)
        edi=comments[i]
        body=refine(t,(edi['body'] if edi['body']!='-' else g['body']))
        opening3=first(t)
        ce=opening3+body
        memo=dict(i=i,q=t['q'],R3=ce,T3=note,opening=opening3,body=body,proof=t['link'],
                  skip_reason=OMIT.get(i),source=t['source'],review=d,restored=i in ADDED,
                  body_changed=g['body']!=body,ce_diff=edits(g['R2'],ce),teacher_diff=edits(t['T2'],note))
        result.append(memo)
    return result
