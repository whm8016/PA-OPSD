"""Rebuild the exact signed-off texts after wording review. Preserve the earlier snapshot."""
import sys
from statistics import mean
from collections import Counter
from . import *
from . import materials,clarify
from .edition import retention
from .appendix import tab,render
D=R/'package_check02'

def collect():
    summary=materials.run()
    clarify.freeze_changes()
    checked=rows(materials.D/'inputs.jsonl')
    texts={v['i']:v for tag in ['blind2','blind3','blind5']for v in rows(R/tag/'texts.jsonl')}
    changes=[]
    for t,x in zip(cases(),checked,strict=True):
        i=t['i'];y=texts[i]
        assert i==x['i'] and x['q']==t['q'] and y['R0']==t['R0'] and y['T0']==t['T0']
        assert x['teacher']==digest(y['T3']) and x['teacher_len']==len(ids(y['T3']))
        r=y['R3']
        ce=digest(r);sizes=materials.length_read(r);keep=retention(y['R0'],r)
        assert sizes['last']==x['question'] and keep['question']==x['retention']['question']
        if ce!=x['ce']:
            assert i in clarify.RULES and x['method']=='partial' and r!=y['R0']
            before=clarify.RULES[i][2]+r.split('。',1)[1]
            assert digest(before)==x['ce']
            changes.append(dict(i=i,old=x['old'],before=before.split('。')[0],after=r.split('。')[0]))
            x.update(ce=ce,retention=keep,ce_changed=True);x['sizes']['R']=sizes
        assert x['sizes']['R']==sizes and keep==x['retention']
        assert (x['old'] is None and not x['references']) or x['old'] in x['references']
    assert [a['i']for a in changes]==[59,100]
    assert len(checked)==len(texts)==128
    lengths=[x['sizes']['R'] for x in checked]
    cost=dict(n=len(lengths),mean=round(mean(a['n']for a in lengths),2),max=max(a['n']for a in lengths),
              with_question=sum(a['pos']is not None for a in lengths))
    for n in ['192','512']:
        cost[n]={k:[x['i']for x in checked if x['sizes']['R']['limits'][n][k]] for k in ('body_over','eos_over','lost_question')}
    summary['by_version']['R']=cost
    res=[x['retention']for x in checked]
    summary.update(modified=[x['i']for x in checked if x['ce_changed']],
        over_old=sum(x['sizes']['R']['n']>=x['sizes']['R0']['n']for x in checked),
        preserved=round(100*sum(x['keep']for x in res)/sum(x['length_old']for x in res),2),
        sentences=sum(x['same_sentences']for x in res),old_sentences=sum(x['total_sentences']for x in res),
        last=dict(Counter(x['question']for x in res)),style=dict(Counter(x['method']for x in checked)))
    assert len(summary['modified'])==18 and sum(x['note_changed']for x in checked)==10
    assert sum(len(x['references'])for x in checked)==123
    return checked,summary,changes

def run(write=False):
    records,s,changes=collect()
    if write:D.mkdir()
    assert D.is_dir()
    m=dict(prior=sha(materials.D/'manifest.json'),blind5=sha(R/'blind5/manifest.json'),
        plan=sha(clarify.PLAN),code=sha(SRC/'updated.py'),teacher_changed_from_previous=0,training=0,api=0)
    for k,v in [('inputs.jsonl',records),('summary.json',s),('changes.json',changes)]:
        if write:freeze(D,k,v)
        assert (rows if k.endswith('.jsonl')else read)(D/k)==v
        m[k]=sha(D/k)
    stats=s['by_version']['R']
    article=['# 交付版的长度、末问与旧题指代',
      '第二轮核查发现，“这道题你以前做过”容易让人以为学生做过眼前这道原题。回查后确定有旧题支持的是题型和那次正误。只改这两句，后半段、提问、教师输入和可见卡均与前次补查相同。第二轮原判与复核分开保留。具体方案见[新旧题区分](新旧题区分补查说明.md)。',
      tab(['人','旧题','补充前的句子','实际交付'],[[u['i'],u['old'],u['before'],u['after']]for u in changes]),
      f"重新核过 128 人，包含补查修改的 18 份示范和其中 10 份备课。相对旧示范，{s['style']['partial']} 份局部改动、{s['style']['replace']} 份更换正文、{s['style']['unchanged']} 份未改。去掉空白和格式符后保留字符 {s['preserved']}%，原句 {s['sentences']} / {s['old_sentences']}，{s['last']['same']} 人保留原来的末问。{s['over_old']} 人修订后未变短。",
      tab(['每列均为 128 人','平均词元','最大词元','正文超过 192','末问在 192 内写不完','超过 512'],
          [[title,t['mean'],t['max'],len(t['192']['body_over']),len(t['192']['lost_question']),len(t['512']['body_over'])]
           for k,title in [('R0','首版旧示范'),('R3','第二轮冻结候选'),('R','拟用示范')]for t in [s['by_version'][k]]]),
      '以上为逐字复述时的界限，未测模型实际输出。192 个词元内放不下末问的是第 '+ '、'.join(map(str,stats['192']['lost_question']))+' 人。教师新增文字、学生可见输入、学情记录和数学提示均未因这两句改变。',
      '[每人长度和散列](package_check02/inputs.jsonl) · [最终统计](package_check02/summary.json) · [前一次快照，旧题配对仍适用](交付长度与提问.md)']
    m['article']=render(R/'交付版长度与旧题.md',article)
    if write:freeze(D,'manifest.json',m)
    assert read(D/'manifest.json')==m
    return s

def compare(items,released,meta):
    s=run()
    for z,v,w in zip(items,released,rows(D/'inputs.jsonl'),strict=True):
        assert v['i']==w['i'] and v['ce']==digest(z['content'])==w['ce']
        assert v['note']==digest(section(z))==w['teacher']
        assert v['ce_tokens']==w['sizes']['R']['n']and v['note_tokens']==w['teacher_len']
        assert digest(z['public'])==w['public']
    assert meta['additional']==s['modified']and meta['avg_ce']==s['by_version']['R']['mean']
    assert meta['avg_note']==s['avg_note'] and meta['over192']==len(s['by_version']['R']['192']['body_over'])
    return s

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('freeze','verify')
    s=run(sys.argv[1]=='freeze')
    print(s['by_version']['R'],s['preserved'],s['sentences'],s['last'],s['over_old'])
