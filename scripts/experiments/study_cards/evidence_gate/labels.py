"""One Codex review. Record judgements before loading the arm key."""
from .panel import BASE, verify, sha, Path, sys, save, write, read
from .blind import key
from .compare import ORDER
from collections import Counter

MARKS="""126 AP CP CP CP
108 CP CP AP AE
123 AP CU CU CP
6 CE CP AE AP
125 AP AU AP AE
29 AE AE AE AE
130 CE AE CE CP
14 AE CE CE AE
140 CP CP CP AP
2 CE AU AP CP
59 AE CU CU AE
20 AE BE BE AU
5 CE CE CE AP
79 CE CP CP CP
55 AP AU BP AE
13 CP CP AP AE
15 CE CU CE AE
18 CP CE AE AE
22 CP AU CP AP
58 CP CP AP AP
107 AX BX AX AX
121 AX AX AX AX
87 AX AX CX CX
82 CX CX CX AX
12 CX AX CX CX
77 AX AX AX AX
37 AX AX BX
45 CX AX AX CX
109 AX AX CX AX
134 AX AX CX
71 AX CX CX CX
11 CX AX AX CX"""
NOTES={
    "108c": "预设之前做过鸡兔同笼，问感受。",
    "108d": "假设全是鸡时每只兔少算两条，文中写成多算。",
    "123b": "代入公式正确，末问把括号内出现次数和系数混在一起。",
    "123c": "写了正确等式，但“出现几次”不能直接确定系数，按有歧义。",
    "6a": "误把总数当小兰张数，四份又改成 90。",
    "6c": "新总数不等于小红的三倍。",
    "125a": "本题先比较广州两路成本有效，非一般贪心最优的证明。",
    "125b": "把十台都发往低价城市与广州仅需四台相冲突，假设问法未作结论。",
    "125d": "北京到广州是 500，非 1000。",
    "29a": "截断前已要求从一份直接减去增加的量，应从两份减。",
    "29b": "引入总数不变、人数变多的错误类比，且预设分糖果练习。",
    "29c": "应以两份减 20，不能一份减 20。",
    "29d": "明说总钱数没变且人数关系变了，与原题矛盾。",
    "130a": "第三次运出错说成运进。",
    "130b": "把运进前后混在一起，倒推漏减 150。",
    "130c": "最后剩 300 发生在第三次之后，倒推符号也写反。",
    "14a": "去除两个端点剩 14 个，非 15；另已代答。",
    "14b": "式子对，但每个角多算一次，原文称多算两次。",
    "14c": "四角本为重复计数，误说少算。",
    "14d": "去四角不形成新的 14×14 正方形。",
    "2a": "右边 3 乘方块，非乘括号里的差。后续列式正确。",
    "2b": "声称之前玩过移项游戏。右边加括号未实质推进。",
    "59a": "对选项和首个算式的解释错误。",
    "59b": "只尝试用 1 和 2 得零，无法构成可行解法。",
    "59c": "中间值接近零不能指导最后得到零。",
    "59d": "把第二步限成加或乘，漏减号。",
    "20a": "声称首运算必须乘除才可能是整数。",
    "20b": "建议除以零。",
    "20c": "四个 3 用去两个后还剩两个，非三个。",
    "20d": "让学生试的串不是给定选项，不能直接推进比较。",
    "5a": "两处的变化之和不是错误结果 90。",
    "5b": "题目问变大多少，却用 30−80 表示。",
    "5c": "题目问变大多少，却用 30−80 表示。",
    "79a": "刚才遇到挑战可指当前错题；只乘前两步漏第三个位置。",
    "79b": "推测着急可指当前题，没有引用另一段经历。",
    "55b": "代数表示正确，但由乘法类比到加法、看有没有 2 的判据不明确。",
    "55c": "泛称之前做过，未指称某一道具体经历。",
    "55d": "把两个奇数作为一奇一偶的例子并暗示和为奇数。",
    "13d": "前后均为三人，却声称这次多一个人。",
    "15a": "转移不改变总量，文中称多 40 个。",
    "15b": "所求倍数尚未知，未提出可算路径。",
    "15c": "给 20 不能直接推出一份是 20。",
    "15d": "差是两份，不能称原来 3 倍差。",
    "18a": "乙比自己原有数多 6；未直接声称两人差 6，后问相差量可以作答。",
    "18b": "转移后差是 12，非 6。",
    "18c": "转移后差是 12，非 6。",
    "18d": "混淆和与差，差不是 4 份。",
    "22a": "把右式理解为带符号系数相加，两边均保留原式。",
    "22b": "第三步等式表述含糊，未说清系数。",
    "37c": "预设做过题，未指定之前做的具体题型。",
    "107b": "开放提问，但预设之前做过题。",
    "11b": "明说已掌握并把错误归于粗心。"
}

def run(out):
    out.mkdir()
    source=BASE/'blind01'
    assert sha(source/'anonymous.jsonl')=='ef575150606a1ecbe7058f96025ebb9d8b4f115bf6f5c2e6a1443419c91ef1b4'
    assert sha(BASE/'复核口径.md')=='d3ee6271d9ab30d53dec49c4190141af095ce587cb1514ccba11202643c349e4'
    marks={}
    for line in MARKS.splitlines():
        i,*codes=line.split()
        for j,code in enumerate(codes):
            k=i+'abcd'[j]
            assert k not in marks
            marks[k]=code
    drafts=read(source/'anonymous.jsonl')
    assert len(marks)==len(drafts)==126 and set(marks)=={x['label'] for x in drafts}
    assert set(NOTES)<=set(marks)
    for x in drafts:
        k=x['label'];h,m=marks[k]
        assert key(x['text'])==x['digest'] and h in 'ABC' and m in ('X' if x['image'] else 'PEDU')
        if m in 'EDU':assert k in NOTES
    save(out/'frozen.json',dict(marks=marks,notes=NOTES,code=sha(Path(__file__)),plan=sha(BASE/'复核口径.md'),drafts=sha(source/'anonymous.jsonl')))
    audit=BASE/'audit_full01'
    assert verify(source)['source']==sha(audit/'verified.json')
    matched={x['number']:x for x in read(audit/'matched.jsonl')}
    seen=set();rows=[]
    for x,l in zip(drafts,read(source/'links.jsonl'),strict=True):
        k=x['label'];i=l['number']
        assert int(k[:-1])==i and k==l['label'] and x['digest']==l['digest']
        for a in l['sources']:
            b=matched[i][a]['blank']
            assert b['text']==x['text'] and (i,a) not in seen
            seen.add((i,a))
            rows.append(dict(number=i,arm=a,label=k,code=marks[k],note=NOTES.get(k,''),cap=b['cap'],digest=l['digest']))
    assert seen=={(i,a) for i in matched for a in ORDER} and len(seen)==128
    write(out/'rows.jsonl',rows)
    result={}
    for a in ORDER:
        z=[x for x in rows if x['arm']==a]
        assert sum(x['code'][1]=='X' for x in z)==12
        result[a]=dict(history=Counter(x['code'][0] for x in z),math=Counter(x['code'][1] for x in z),
                       joint=sum(x['code']=='CP' for x in z),cap=sum(x['cap'] for x in z),
                       cap_text=sum(x['cap'] and x['code'][1]!='X' for x in z))
        print(a,result[a])
    save(out/'results.json',result)
    save(out/'done.json',dict(source=sha(source/'done.json'),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
