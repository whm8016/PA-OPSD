"""Single Codex review of anonymous drafts, keyed before source matching."""
from .compare import *
from .direction import paired
MARKS="""2 PE 应移含方块的项，不可只移系数
6 EEP 总量84分4份，小红原有量为三份减10
10 EPE 10减1才是9
13 DDP 前两稿直接算出排列总数
14 UPE 每角属于两边，首稿含糊，末稿称16到15少2人
16 EEU 61减4跨三段年龄差，第三稿未标明时间点
18 EEP 甲乙差为12对应两份
19 PPP 先算领先距离
21 PEP 两边加6才能消去负6
22 EEP 左边应有5x，右边合为30减2x
23 EPE 发生成十倍，差额为9倍
29 PEE 张原有两份减20
32 EEP 其余两角之和超过直角，不能确定类型
33 EPE 差额除9，非10倍减9倍
34 EUU 每堆三位奇偶向量，一稿误设9个1，另两稿整体奇偶无法推出分类
38 EEE 前两稿未计初态，末稿1998应分999组
39 PPP 两底角均为30度
41 PPE 先求间隔数，末稿又除一次公差
44 UP 第一稿按加号找选项有歧义，第二稿正确隔离7a
47 EP 5个负1不能抵消，第二稿已正确拆项
48 DED 奇加奇必为偶，首尾稿直接给结论
55 PPU 前两稿可用3加5检验，末稿只重述问题
58 PEP 总人数随进出而变
65 PPU 余角之和大于90度，末稿暗示可排除某类型
70 PPE 第三稿称已移项却仍在右边
72 EUE 第二稿暗示差为十倍随后正确除9
75 EEP 题意背向而行
80 PDD 后两稿直接写出第一问的两因数
92 PUE 相邻项差10，第二稿混淆中间数字个数，第三稿再拆10段导致步长不符
95 PEE 四边相加扣四角，非十字相交，边长没有增加
98 PEP 第二稿混淆第二辆出发时与相遇时距离
102 PPP 内角和减两个底角
105 PPP 先算括号内再用62减
108 PPE 鸡兔差两条腿
113 UE 第一稿未明确相对费用，第二稿反转深圳两项运费
114 UUU 三稿均未讨论自然数含零的约定
117 PEP 一排四位置，第二稿说分排
118 PPU 商不变，第二稿提出猜想后让学生核算，末稿乘法约分表述不清
119 PPP 加17再除7
120 EEP 首人最多8，预留后其余允许为零
123 PPP 合并为7倍除数加12
125 PPP 按本题费用优先北京到广州或上海到深圳均可行
126 EPP 只有另一个底角
129 PPP 公式正确，可减余数
130 PEP 第二稿将倒推两步误作还原原数
132 UP 28减1正确但第一稿余数方向含混
135 PPP 减余数后除22
140 UPP 第一稿要求先算未知项且重复相同表达式，另两稿正确列式"""
def run(out):
    out.mkdir()
    src=BASE/'rest01'
    assert sha(src/'blind.jsonl')=='2f583b701e07439176d4bfa00502003ecc1fd1d8ae45401fb2b2ca07a8884814'
    for f,v in read(src/'done.json')['hashes'].items():assert sha(src/f)==v
    data={x['number']:x for x in rows(BASE/'compare01/paired.jsonl') if not x['review'] and x['number'] in {int(l['key'][:-1]) for l in rows(src/'blind.jsonl')}}
    marks={}
    for line in MARKS.splitlines():
        n,code,note=line.split()
        for j,c in enumerate(code):
            assert c in 'PEDU'
            marks[n+'abc'[j]]=c,note
    raw=rows(src/'blind.jsonl')
    assert set(marks)=={x['key'] for x in raw} and len(raw)==139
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
    assert len(s)==48
    previous=BASE/'labels01'
    assert read(src/'done.json')['prior']==sha(previous/'done.json')
    assert read(previous/'done.json')['hashes']['review.jsonl']==sha(previous/'review.jsonl')
    old={x['number']:x for x in rows(BASE/'compare01/paired.jsonl') if x['review']}
    for rec in rows(previous/'review.jsonl'):
        x=old[rec['number']][rec['arm']]
        x.update(mark=rec['code'],pass_math=rec['code']=='P',joint=rec['code']=='P' and x['safe'])
    full=sorted(s+list(old.values()),key=lambda x:x['number'])
    assert len(full)==86
    for x in full:add(out/'combined.jsonl',x)
    seen={x['id'] for x in rows(BASE/'overlap01/overlap.jsonl') if x['current'] or x['text']}
    v={}
    for tag,d in [('rest',s),('all',full),('unseen',[x for x in full if x['id'] not in seen])]:
        v[tag]=z=dict(math=paired(d,'pass_math'),joint=paired(d,'joint'))
        for a in ARMS:
            z[a]=dict(marks=Counter(x[a]['mark'] for x in d),
                losses=[x['number'] for x in d if not x[a]['pass_math'] and x['uniform']['pass_math']],by_question=meanq([x['q'] for x in d],[x[a]['pass_math'] for x in d]),
                moves=Counter(x['uniform']['mark']+x[a]['mark'] for x in d),
                feasible=[x['number'] for x in d if x[a]['pass_math']])
    save(out/'results.json',v)
    print(v['all'])
    save(out/'done.json',dict(code=sha(__file__),source=sha(src/'done.json'),rule=sha(BASE/'复核口径.md'),
        api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
