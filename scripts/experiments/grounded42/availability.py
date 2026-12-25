"""Check whether score differences persist where all expert references are visible. Descriptive only."""
import sys
from . import R,SRC,sha,dump,read,rows
from .reasons import mean4
from .attest import LABELS
from .tables import num,table,saved

def split(v):
    if v['tied']:
        assert v['outside']
        return 'tied'
    if v['outside']:
        assert v['offcard_prior'] and not v['unknown']
        return 'earlier'
    if v['explicit']:
        assert v['all_in'] and v['oncard']
        return 'shown'
    return 'none'

DESC={'all':'全体','shown':'旧题号均可见','tied':'有旧题号只能查到同刻',
      'earlier':'卡外题都严格在先','none':'未显式引用旧题号'}

def answer(folder,notes,dest):
    p=R/folder;f=R/notes;target=R/dest
    target.mkdir()
    v=read(p/'stats.json')
    c=read(p/'context/proof.json')
    h=read(f/'proof.json')
    assert c['source']==sha(p/'stats.json')==h['stats']
    assert c['results']['expert']['sha']==sha(p/'context/expert.jsonl')
    assert v['answers']==sha(p/'answers.jsonl') and h['reasons']==sha(f/'reasons.jsonl')
    assert h['source']==folder and h['program']==sha(SRC/'reasons.py')
    entries=rows(p/'answers.jsonl')
    groups={k:[] for k in DESC}
    for x,y,z in zip(entries,rows(p/'context/expert.jsonl'),rows(f/'reasons.jsonl'),strict=True):
        assert x['i']==y['i']==z['i'] and x['q']==y['q']==z['q']
        groups['all'].append(x['i'])
        groups[split(y['metrics'])].append(x['i'])
    assert {k:len(a) for k,a in groups.items()}==dict(all=140,shown=48,tied=41,earlier=21,none=30)
    data={}
    for group,index in groups.items():
        sub=[entries[i-1] for i in index]
        def scores(k):
            good=[x[k] for x in sub if x[k]['scores']]
            return dict(n=len(sub),valid=len(good),
                mean=sum(mean4(x) for x in good)/len(good) if good else None,
                history=sum(x['scores']['history_score'] for x in good)/len(good) if good else None)
        data[group]={k:scores(k) for k in v['scored']}
        assert all(r['n']==r['valid'] for r in data[group].values())
    assert all(data['all'][k]['mean']==v['stats'][k]['mean']['mean4'] for k in v['scored'])
    dd=dict(program=sha(SRC/'availability.py'),rows=groups,by_group=data,
          reasons=sha(f/'proof.json'),proof=sha(p/'context/proof.json'),
          api=0,updates=0,post_hoc=True)
    dump(target/'summary.json',dd)
    text=['# 专家稿引的旧题，能在这名学生的卡上找到吗',
          '按精确方括号题号检查专家稿。排除本题编号后，先看是否有旧题只与当前作答同刻，再看是否有其他卡外旧题，余下分为全可见与未明确编号。以下按人去重，四种情况合计 140 人。未标号不表示没有历史联系。',
          '这是看到修订稿评分后的复核。只解释前面同一批已评分的回复。每列题目难度和人数不同，不能把列间差异归因于卡是否完整，不能把分组当作另一次独立验证。']
    for metric,title in [('mean','官方 Content 四项均分'),('history','其中历史利用一项')]:
        text+=['## '+title,table(['首答']+[DESC[k]+' '+str(len(groups[k])) for k in groups],
           [[LABELS[k]]+[num(data[u][k][metric]) for u in groups] for k in v['scored']])]
    text+=['## 分数和第一步的判断分歧',
       '只看 86 名纯文字题学生。这里的第一步合格指给出正确可做的操作、没有明确数学错、没有代答，也没有无据个人操作、旧题正误说反或题面细节错误。允许不引旧题。这个条件仅供排查，单次 AI 判读和官方四项均分衡量的内容不同。下表是修订稿加 OPSD 相对只学修订稿的变化。']
    pairs=h['summary']['clean-cleance']
    assert not pairs['missing']
    text+=[table(['第一步','加 OPSD 分高','平分','只学修订稿分高'],
        [[name,*[pairs['counts'][a+'/'+s] for s in ('win','tie','loss')]] for a,name in
            [('gain','只有加 OPSD 合格'),('same','均合格或均不合格'),('lost','只有只学正文合格')]])]
    def link(i):
        return '[第 '+str(i)+' 人](../'+folder+'/逐人对照.html#dev-'+str(i)+'-clean-cleance)'
    assert 105 in groups['tied'] and 52 in groups['shown']
    assert 105 in pairs['indices']['lost/win'] and 52 in pairs['indices']['lost/win']
    text+=[link(105)+'的两份回复都先问 46 减 6。联合组还说学生以前搞反括号内的顺序，没有步骤证据，得 4.00。只学正文组得 2.75，裁判认为它引第 1387 题生硬，专家稿用第 404 题更合适。第 404 题与当前作答时间相同，学生模型从未在本次卡上看到这条记录。',
       link(52)+'的专家稿和两组学生模型都能看到第 3812 题。联合组提到这名学生当时发现了抄错的数，历史只记录结果。只学正文组说清了多写一个 0 使原数乘十，裁判认为“写出正确差和错误差的关系”这个提问仍不够具体。可以再问“减数没变，两个差相减时，剩下几个原来的被减数？”',
       '只学正文组第一步符合判据、同时四项均分更低的 18 人依次为 '+ '、'.join(link(i) for i in pairs['indices']['lost/win'])+'。在对照页展开“裁判给出这个分数的理由”，可查接口返回的评分评语。单条评语可说明裁判写下的理由，不能证明某种措辞导致了分数变化。',
       '[分组和人数](summary.json) · [交叉表与逐人序号](../'+notes+'/proof.json) · [原始评语与来源摘要](../'+notes+'/reasons.jsonl) · [专家稿题号复核](../'+folder+'/context/expert.jsonl)']
    digest=saved(target/'核对.md',text)
    print('verified',digest,len(v['scored']),groups.keys())
if __name__=='__main__':answer(*sys.argv[1:])
