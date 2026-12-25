"""Supplemental triage audit against the snapshot frozen before the second read.
The first opinion influenced that snapshot. These are disagreement counts, not
held-out estimates or evidence that agreement with the reviewer is correctness.
"""
from . import *
from .arbiter import RISK
from .appendix import tab, render, LABEL
RULES={'one':'只看第一轮','two':'只看第二轮','both':'两轮都标才查','either':'任一轮标出就查'}
SUB={'P':'无据解法、用时或错因','S':'无据状态','M':'数学错误','A':'直接代答'}
def decide(x,y):
    return {'one':x,'two':y,'both':x and y,'either':x or y}

def report(records,baseline):
    assert len(baseline)==len(records)==128
    assert all(x['i']==b['i']==i for i,(x,b)in enumerate(zip(records,baseline,strict=True),1))
    indexes=set(range(1,129))
    def counts(ref,suspect):
        assert ref<=indexes and suspect<=indexes
        return dict(n=128,affected=len(ref),flagged=len(suspect),hit=len(ref&suspect),
              missed=sorted(ref-suspect),extra=sorted(suspect-ref),clear=len(indexes-(ref|suspect)))
    def score(f,g):
        reviewed={r['i']for r in baseline if f(r)}
        marked={k:set()for k in RULES}
        for x,r in zip(records,baseline,strict=True):
            assert x['reviews'][0]==r['blind']
            for key,v in decide(*(g(row)for row in x['reviews'])).items():
                if v:marked[key].add(x['i'])
        return {k:counts(reviewed,c)for k,c in marked.items()}
    def alert(row,keys):
        return any(bool(set(row[side]['blind'])&set(RISK))or'N'not in row[side]['blind']for side in keys)
    def issues(r,keys):
        return any(bool(set(r[side])&set('PSMA'))for side in keys)
    def same_tag(side,ch):
        return score(lambda r:ch in r[side],lambda row:ch in row[side]['blind'])
    per={side:{ch:same_tag(side,ch)for ch in SUB}for side in ('R0','T0')}
    index={}
    for name,parts in [('R0',['R0']),('T0',['T0']),('both',['R0','T0'])]:
        index[name]=score(lambda b:issues(b,parts),lambda row:alert(row,parts))
    fail=[]
    for side in ('R0','T0'):
        for tag in SUB:
            for n in per[side][tag]['either']['missed']:
                x=records[n-1];items=[u for u in x['samples'][side]if u['tag']==tag]
                fragment=items[0]['quote']if items else ''
                assert not fragment or fragment in x['body'][side]
                fail.append(dict(i=n,side=side,tag=tag,fragment=fragment,
                   kept=tag in x['tags'][side],b1=x['reviews'][0][side]['blind'],b2=x['reviews'][1][side]['blind']))
    return dict(per=per,queue=index,miss=fail,reference=sha(R/'repair01/round1.jsonl'))

def page(d):
    y=d['natural'];v=y['per'];m=y['queue']
    def fmt(n,s):
        return [n,s['affected'],s['flagged'],s['hit'],len(s['missed']),len(s['extra']),s['clear']]
    def show(group):
        return tab(['查看规则','首轮证据有问题','会排查','查到涉及者','涉及者未查','额外排查','双方均无'],
              [fmt(label,group[k])for k,label in RULES.items()])
    def people(ls):return '、'.join(map(str,ls))or'无'
    c=m['both']
    p=['# 只复核模型标红的稿件，会漏掉什么',
       '补充分析，仅使用原来 128 份示范和同一批人的 128 份备课，以及两轮已有的匿名判读。用第二轮开始前已冻结的[首轮证据记录](repair01/round1.jsonl)作参照。在第二轮提出新意见后做出的更改没有倒填。第一轮模型意见参与了参照形成，两轮同型号模型可以共同误判。这是排查覆盖情况，不是相对于独立专家金标的准确率。',
       '## 如果一人只要有一份可疑就两份一起复核',
       '每个学生只算一次。“有问题”按首轮记录中任一份存在无据的过程或状态推断、数学错误、代答计算。“会排查”更宽，只要有一份被模型标出任一风险，包括缺图、卡外、待确认，或否认存在可执行的一步，就安排两路核对。多查可能发现其他问题，不等于误报。',
       show(c),
       f"如果要求两轮都提示才查，会漏掉 {len(c['both']['missed'])} 名首轮查到问题的学生。任一轮提示就查，会查 {c['either']['flagged']} 人，未排到的涉及者为 {people(c['either']['missed'])}。即使人被排到，也可能没指出具体错句。训练材料的放行仍按逐项查证执行。"]
    for k in ('R0','T0'):
        p+=['### 只看'+LABEL[k]+'的报警并核查该稿',show(m[k])]
    p+=['## 是否指出了同类问题',
        '以下要求同一份材料、同一类别被标记。只标出另一类不算命中。同一人同一类多句也只算一次，不能保证两轮指出同一句。每行 128 人，各类可重叠。',
        tab(['材料','类别','首轮证据记录','第二轮同类命中','第二轮未标','第二轮额外标','两轮都标且有据','两轮都没标但有据'],
           [[LABEL[k],title,g['two']['affected'],g['two']['hit'],len(g['two']['missed']),len(g['two']['extra']),
             g['both']['hit'],len(g['either']['missed'])]for k in ('R0','T0')for tag,title in SUB.items() for g in [v[k][tag]]]),
        '## 两轮都没标出同一类别的原句',
        '可以通过编号回查同一人的完整上下文、数学说明及原稿。完整结论看是否在终审核对后保留该类标记。这里只筛选分歧，不能因为两轮都没有标记就直接判定句子正确。',
        tab(['原文','材料','首轮证据类别','能定位的片段','最终仍保留此类'],[
          [f"[第 {x['i']} 人](逐人对照.html#{x['i']}-{int(x['side']=='T0')})",LABEL[x['side']],SUB[x['tag']],
           x['fragment']or'见历史判读', '是' if x['kept']else'否'] for x in y['miss']]) if y['miss'] else '无。',
        '所有交叉项在 [summary.json](final01/summary.json) 的 natural 中。其余受控短句和原话回填见[核验方法核对](核验方法能发现什么.md)。']
    return render(R/'只查报警够不够.md',p)
