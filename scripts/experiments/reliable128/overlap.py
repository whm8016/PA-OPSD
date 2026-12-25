"""Record question-ID exposure. Do not load answers, predictions from generated runs or grades.
Keep every development learner. The frozen materials predate this supplementary check.
"""
from . import *
from .expanded import archive_full,key
from .appendix import render,tab
from ..dk_teacher128 import MATCH,R as STAFF,qid,header
from ..dk_teacher128.evidence import date
from collections import Counter
import sys

D=R/'overlap01'
PLAN=R/'题号交集补查说明.md'
NAMES={'pool':'420 人当前题','current':'128 人当前题','full':'严格更早的完整历史','tied':'同一时刻的记录（排除）',
    'visible420':'420 人原始卡内可见旧题','visible128':'128 人实际可见旧题','CE':'拟用示范引用的旧题','teacher':'拟用备课引用的旧题'}

def build():
    assert sha(MATCH/'manifest.json')==read(G/'uniform/config.json')['pin']
    assert sha(MATCH/'sft420.jsonl')==read(MATCH/'manifest.json')['hashes']['sft420']
    assert sha(STAFF/'dev.jsonl')==read(STAFF/'plan.json')['files']['dev.jsonl']
    assert sha(R/'package_check01/inputs.jsonl')==read(R/'package_check01/manifest.json')['inputs.jsonl']
    status=rows(R/'package_check01/inputs.jsonl')
    train=rows(MATCH/'sft420.jsonl');dev=rows(STAFF/'dev.jsonl')
    assert all(set(u)=={'id','public','prediction'}for u in dev)
    assert len(set(x['id'].split('|')[0]for x in train))==len(train)==420
    assert len(set(x['id'].split('|')[0]for x in dev))==len(dev)==140
    assert not ({x['id'].split('|')[0]for x in train}&{x['id'].split('|')[0]for x in dev})
    assert set(t['id']for t in train)==set(read(G/'uniform/config.json')['ids'])
    assert set(t['id']for t in dev)==set(read(PANEL)['dev'])
    dcounts=Counter(qid(x)for x in dev)
    info={k:[]for k in NAMES};diff=[]
    for i,y in enumerate(train,1):
        info['pool'].append((i,qid(y)))
        for h in card(y)['可引用历史']:
            assert date(h)<date(header(y))
            info['visible420'].append((i,key(h)))
    train_by={x['id']:x for x in train}
    for (t,early,tied),z,fit in zip(archive_full(),status,rows(FIT),strict=True):
        i=t['i'];assert i==z['i'] and t['id']==fit['id']
        prev=train_by[t['id']]
        assert header(prev)==header(fit)and prev['prediction']==fit['prediction']
        if prev['public']!=fit['public']:
            old=card(prev);before=old['可引用历史']
            old['可引用历史']=[line for line in before if key(line)!=t['q']]
            assert old==card(fit)and len(before)==len(old['可引用历史'])+1
            diff.append(dict(i=i,q=t['q'],removed=1,why='当前题同号的更早历史从可引用列表中移除，公开统计不变'))
        a=set(map(key,t['history']))
        assert set(z['references'])<=a and (not z['old'] or z['old'] in a)
        for kind,qs in [('current',[t['q']]),('full',list(map(key,early))),('tied',list(map(key,tied))),
                        ('visible128',list(map(key,t['history']))),('CE',z['references']),('teacher',[z['old']]if z['old']else [])]:
            info[kind].extend((i,q)for q in qs)
    stats={};sets={}
    for name,ex in info.items():
        u=Counter(q for i,q in ex);same=set(u)&set(dcounts)
        sets[name]=same
        stats[name]=dict(people=420 if name in ('pool','visible420')else 128,n=len(ex),qn=len(u),
            overlap=len(same),events=sum(u[q]for q in same),train=len({i for i,q in ex if q in same}),
            dev=sum(dcounts[q]for q in same),qs=sorted(same,key=int))
    assert stats['pool']['overlap']==stats['current']['overlap']==0
    assert (len(dcounts),stats['pool']['qn'],stats['current']['qn'])==(92,112,57)
    assert stats['visible128']['n']==309 and stats['full']['n']==25329 and stats['tied']['n']==143
    assert sets['CE']==sets['teacher']<=sets['visible128']<=sets['visible420']
    assert len(diff)==1 and diff[0]['i']==43 and diff[0]['q']=='448'
    counts=Counter();byq=[]
    for q in sorted(dcounts,key=int):
        seen={k:[i for i,x in v if x==q]for k,v in info.items()}
        key0=next((k for k in ['CE','visible128','visible420']if q in sets[k]),'not_shown')
        counts[key0]+=dcounts[q]
        byq.append(dict(q=q,n=dcounts[q],first=key0,ids128=seen['CE'],visible128=seen['visible128'],
              teacher=seen['teacher'],visible420_count=len(seen['visible420'])))
    assert sum(counts.values())==140
    return dict(note='仅比题号，不用开发回复筛选或查漏，不把交集视为得分变化的原因',
        source=sha(MATCH/'sft420.jsonl'),dev_prompt=sha(STAFF/'dev.jsonl'),
        sample=sha(PANEL),input_sha=sha(R/'package_check01/inputs.jsonl'),rows=stats,
        n=140,devq=92,groups=dict(counts),changed_card=diff),byq

def show(s,g):
    d=s['rows'];f=s['groups']
    return render(R/'哪些旧题也在开发集.md',[
      '# 当前题互不重复，历史旧题会重合',
      f"固定训练池 420 人的当前题有 {d['pool']['qn']} 道，开发集 140 人有 92 道。两边学生和当前题号交集均为空。拟用示范与备课中引用的旧题，有 {d['CE']['overlap']} 道也是开发集某些人的当前题，涉及 {d['CE']['dev']} 名开发学生。题目来自其他学生的真实历史，核对只看题号，未使用开发作答、评分或答案挑选材料。",
      tab(['检查材料','训练人数','出现次数','题数','同号题数','同号次数','涉及训练学生','涉及开发学生 / 140'],
          [[title]+[d[k][key]for key in ['people','n','qn','overlap','events','train','dev']]for k,title in NAMES.items()]),
      '严格更早的完整历史只是原始记录，公开输入仅展示卡内旧题和汇总统计。第 43 人在第一阶段的卡里出现过同题 448，续训 128 人构建输入时已移除该条，仅留下早期汇总统计。此项沿用既有清理，修订中没有再次改变公开输入。',
      '## 拟用示范引用的是哪些题',
      tab(['旧题号','示范涉及的训练编号','教师备课涉及的训练编号','同题的开发人数'],
          [[x['q'],'、'.join(map(str,x['ids128'])),'、'.join(map(str,x['teacher'])),x['n']]for x in g if x['ids128']]),
      '例如第 119 人历史题 2196 询问等边三角形的三个内角，原稿与拟用稿都有“等边三角形三个角都是60°”这一数学事实。开发集也有 1 人以此为当前题，这一事实足以回答旧题。它不来自开发集标签，但不能据此宣称全体开发题都没有在训练材料中出现过。第 37 人引用的旧题 449 只保留题意，其历史选项不能区分，未按答对表扬。',
      '## 后续首答评测如何解释',
      f"固定 140 人仍为主比较。若单列观察，用事先固定的题号将每人归入一组。拟用稿引用过 {f['CE']} 人，仅在 128 人的公开历史出现、拟用稿未引 {f['visible128']} 人，仅在原 420 人中其余学生的可见卡内出现 {f['visible420']} 人，在上述卡片的旧题号中未见 {f['not_shown']} 人。四组合计 140。最后一组不排除题型近似、未编号的举例、其他训练材料或预训练时见过。",
      '题目难度、图题和知识点分布可能不同。只能在同一组人上配对比较不同模型，不能把组间均分差当成历史引用的因果效果。训练池当前题隔离与历史题是否出现是两件事。该补充检查不改变固定划分或主分母。',
      '[检查范围](题号交集补查说明.md) · [92 道开发当前题的题号清单](overlap01/questions.jsonl) · [统计](overlap01/summary.json)'])

def run(write=False):
    s,g=build()
    if write:D.mkdir()
    assert D.exists()
    k={'summary.json':s,'questions.jsonl':g}
    proof={'script':sha(Path(__file__)),'plan':sha(PLAN),'training':0,'api_calls':0}
    for name,obj in k.items():
        if write:freeze(D,name,obj)
        assert (rows if name.endswith('.jsonl')else read)(D/name)==obj
        proof[name]=sha(D/name)
    proof['page']=show(s,g)
    if write:freeze(D,'manifest.json',proof)
    assert proof==read(D/'manifest.json')
    return s

if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('verify','freeze')
    print(run(sys.argv[1]=='freeze')['groups'])
