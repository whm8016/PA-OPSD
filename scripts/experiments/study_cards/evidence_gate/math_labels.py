"""Freeze the original-card review separately from the 32 matched withdrawals."""
from .panel import BASE,verify,sha,Path,read,write,save,sys,load
from .blind import key
from collections import Counter
MARKS="""126 PPP
108 PPP
123 PUE
6 PEP
125 UEP
29 PUP
130 DPP
14 EUE
140 PUP
2 UEP
59 PEE
20 EEE
5 EEE
79 UPP
55 PEP
13 PPD
15 EE
18 EPE
22 PPP
58 PPE
"""
NOTES={
    "108b": "截断前有完整的假设和求差步骤。",
    "108c": "截断前已求多出腿数，提出求兔数。",
    "123b": "方程正确，但末句说的括号与实际位置不符，合并同类项意图有歧义。",
    "123c": "由除数的七倍得到除数应除以七，非减三。",
    "6b": "新总量除以三得不到小红原来的张数。",
    "125a": "去掉最高价后其余并不一样，问句未给明确结论。",
    "125b": "优先把北京的十台发深圳会迫使上海发四台广州，费用更高。",
    "125c": "核对总供需可行，这题先安排较便宜的上海到深圳可行，不推广。",
    "29b": "第一问混淆了倍数的比较对象，后面分份正确。",
    "130a": "直接给出 400 吨。",
    "14a": "每边扣二没有补回四个角。",
    "14b": "“都在四条边上”有歧义，未明确指每个角被算两次。",
    "14c": "空心与实心在外层没有每面少一圈的差别。",
    "140b": "列式正确，末问减掉右边 320 没说明对两边怎样操作。",
    "2a": "左边展开正确，右边未算却称已算完，移动系数和移动项混淆。",
    "2b": "右式三乘方块，非括号内的差，后式虽对，解释有误。",
    "59a": "提示了符号，尚有一步设问，未直接给选项。",
    "59b": "中间两数必须互为相反数不成立，另代答。",
    "59c": "所述步骤得二，和所选不符。",
    "20a": "试算用了五个 3。",
    "20b": "选项 A 第一个符号为加号，且应先算最后的除法。",
    "20c": "剩下两个 3 却直接写成 3×1×1。",
    "5a": "问增加多少却用 30−80。",
    "5b": "读错造成净增，应从错误数减而非加上变化量。",
    "5c": "问增加多少却用 30−80。",
    "79a": "说缩小到两人却仍用四人，具体四步正确，表述有歧义。",
    "55b": "奇数不能写成一加另一个奇数。",
    "13c": "直接算出 6 种。",
    "15a": "转移二十，差缩小四十，非不变。",
    "15b": "原来相差两份，非三份。",
    "18a": "一增一减后差十二，非不变。",
    "18c": "前段正确而后段方程把零和负十二等同。",
    "58a": "截断前已说清三份，提问一份。",
    "58c": "把离开写成加，进来写成减。"
}

def run(out):
    out.mkdir()
    s=BASE/'math_review01'
    assert sha(s/'drafts.jsonl')=='a1e31c5f0f1c8b660c2fae83209dfd0c27dce6dd57244b2fa54d683a12d9cdad'
    marks={k+'abc'[i]:v for k,line in map(str.split,MARKS.splitlines()) for i,v in enumerate(line)}
    drafts=read(s/'drafts.jsonl')
    assert set(marks)=={x['label'] for x in drafts} and len(marks)==59
    assert set(marks.values())<=set('PEDU') and {k for k,v in marks.items() if v!='P'}<=set(NOTES)<=set(marks)
    save(out/'frozen.json',dict(code=sha(Path(__file__)),marks=marks,notes=NOTES,drafts=sha(s/'drafts.jsonl')))
    f=BASE/'audit_full01'
    assert verify(s)['plan']==sha(BASE/'原卡数学复核.md') and verify(s)['source']==sha(f/'verified.json')
    assert load(f/'verified.json')['hashes']['paired.jsonl']==sha(f/'paired.jsonl')
    raw=read(f/'paired.jsonl')
    rows=[]
    for x,y in zip(drafts,read(s/'links.jsonl'),strict=True):
        k=x['label'];i=y['number']
        assert y['label']==k and i==int(k[:-1])==raw[i-1]['number']
        for a in y['sources']:
            d=raw[i-1][a]
            assert key(d['text'])==x['digest']==y['digest']
            rows.append(dict(label=k,number=i,arm=a,digest=x['digest'],code=marks[k],note=NOTES.get(k,''),cap=d['cap'],safe=d['safe']))
    assert len(rows)==len({(x['number'],x['arm']) for x in rows})==60
    result={}
    for a in ('uniform','plain','paired'):
        z=[x for x in rows if x['arm']==a]
        assert len(z)==20
        result[a]=dict(math=Counter(x['code'] for x in z),joint=sum(x['code']=='P' and x['safe'] for x in z),
            errors_with_good_citation=sum(x['code']=='E' and x['safe'] for x in z),safe=sum(x['safe'] for x in z),cap=sum(x['cap'] for x in z))
    write(out/'rows.jsonl',rows);save(out/'results.json',result)
    save(out/'done.json',dict(source=sha(s/'done.json'),api=0,hashes={p.name:sha(p) for p in out.iterdir()}))
    print(result)
if __name__=='__main__':run(BASE/sys.argv[1])
