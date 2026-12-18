"""Single Codex review of anonymous drafts, keyed before source matching."""
from .compare import *
from .direction import paired
MARKS="""4 PEE 差增加9倍原被减数，不能按差的比值还原
5 EEE 误差为50减3，应从90扣掉47
7 EEE 两个空心方环相差8，边长不能直接减内圈枚数
9 PPE 先减余数再除商，末稿倒推出余数
15 EEE 一方减一方加，原差为50
20 EEU C可拆为两次相除，前两稿误判算术或顺序，末稿试算非选项组合后截断
25 PUE 应为7份除数加12，第二稿代入指代不清，末稿3加6算错
26 EEE 先翻倍再扣补货，初稿混淆第一次卖出前后
27 PUE 总和531分3份，第二稿遗漏较小数到较大数的转换，第三稿误把乙的变化加给甲
30 EPE 先隔离7a，不能在同一边改符号
31 EEE 拆成公差4的两列才成立，4和8并非连续偶数
35 EEP 送出者减5接收者加5，前两稿对接收者或差的描述错误
36 PEP 五个奇数之和为奇数，第二稿奇偶相加规律写反
40 EEE 全按孔雀少46，脚数相差2
43 EEE 分别两位与三位，添零未移动小数点
46 PPE 差12对应2份，第二稿错引当前题另计
49 EEE 原差48对应6份
52 EEE 差额对应9份，末稿虽写9份也把新差错当10份
54 PEE 和加差除2，末稿柏树出现两次
57 PEP 可先固定一堆再分剩下两堆，第二稿允许空堆且混淆重复
59 EEE 应先加再减，三稿含错误推导或顺序
62 EEE 两倍杏树是60，第三稿称两个杏树相减为10
67 EEE 存量应等于所需减缺额，两次各减1本不会都变成每人1本
73 UPE 第一稿末句指代不清，第二稿除9正确，第三稿10减9的解释错误
74 EEE 十位应增加3
76 EEE 18与24的和对应瓶数乘2，不是花的总数
79 PPE 逐位相乘，第三稿声称缩至两人却仍按四人推导
81 PEP 余数小于4，第二稿混淆所求与被除数
85 EEE 备选式的乘除在第二个空
90 PPE 两个a相乘，第三稿误称有三个
96 EUE 中稿差额方向含混，另两稿把缺少写成加号或漏乘人数
104 EEE 99个57，第二问47个加52个再加1个67
106 EEE 新差并非原差的10倍，求出原数也不应添零
115 EEE 总数不变，最后翻倍的是甲
122 PEE 和减差再平分得柏树，和加差平分后不可再加差
131 EEE 正数后也能减，反例为1加3减4
133 DE 首稿直接给出第一问答案，第二稿误导新增两角
139 PEP 差12对应甲现有量的两份"""
def run(out):
    out.mkdir()
    src=BASE/'compare01'
    assert sha(src/'blind.jsonl')=='c5007ae756b004a796c9014409e00cd9cf336c8f76fb0cff43c58c97be0dba17'
    for f,v in read(src/'done.json')['hashes'].items():assert sha(src/f)==v
    data={x['number']:x for x in rows(src/'paired.jsonl') if x['review']}
    marks={}
    for line in MARKS.splitlines():
        n,code,note=line.split()
        for j,c in enumerate(code):
            assert c in 'PEDU'
            marks[n+'abc'[j]]=c,note
    raw=rows(src/'blind.jsonl')
    assert set(marks)=={x['key'] for x in raw} and len(raw)==113
    for x,y in zip(raw,rows(src/'links.jsonl'),strict=True):
        label=x['key']
        assert y['key']==label and x['sha']==y['sha']==hashlib.sha256(x['text'].encode()).hexdigest()
        c,note=marks[label]
        dst=data[int(label[:-1])]
        for a in y['arms']:
            v=dst[a]
            assert v['text']==x['text'] and 'mark' not in v
            v.update(mark=c,pass_math=c=='P',joint=c=='P' and v['safe'],label=label,note=note)
            add(out/'review.jsonl',dict(number=dst['number'],id=dst['id'],q=dst['q'],arm=a,code=c,note=note,safe=v['safe'],cap=v['cap'],key=label))
    s=list(data.values())
    assert len(s)==38 and len({x['q'] for x in s})==33
    seen={x['id'] for x in rows(BASE/'overlap01/overlap.jsonl') if x['current'] or x['text']}
    v={}
    for tag,d in [('all',s),('unseen',[x for x in s if x['id'] not in seen])]:
        v[tag]=z=dict(math=paired(d,'pass_math'),joint=paired(d,'joint'))
        for a in ARMS:
            z[a]=dict(marks=Counter(x[a]['mark'] for x in d),
                by_question=meanq([x['q'] for x in d],[x[a]['pass_math'] for x in d]),
                moves=Counter(x['uniform']['mark']+x[a]['mark'] for x in d),
                feasible=[x['number'] for x in d if x[a]['pass_math']])
    save(out/'results.json',v)
    print(v['all'])
    save(out/'done.json',dict(code=sha(__file__),source=sha(src/'done.json'),rule=sha(BASE/'复核口径.md'),
        api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
