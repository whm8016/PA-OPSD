"""Paired teacher preferences with one changed token and two clustering choices."""
import math,sys,re
from pathlib import Path
import numpy as np
from . import R,read,dump,lines,rows,sha
from .compare import contrast
from . import modal


def decompose(task,result,word):
    j=task['focus']['target']
    assert j==task['focus']['sample'] and word==j+1
    a,b=[result[side] for side in ('target','sample')]
    n=len(task['target'])
    assert n==len(task['sample'])==len(a['lp'])==len(b['lp'])
    assert task['target'][j]==73670 and task['sample'][j]==101075
    assert all(task['target'][i]==task['sample'][i] for i in range(n) if i!=j)
    assert a['lp'][:j]==b['lp'][:j] and a['log_z'][:j+1]==b['log_z'][:j+1]
    assert a['token_logit'][:j]==b['token_logit'][:j]
    assert a['first']==b['first']==len(result['prompt'])-1
    assert a['last']==b['last']==len(result['prompt'])+n-2
    diff=np.asarray(a['lp'])-np.asarray(b['lp'])
    gap=float(diff.sum())
    assert math.isfinite(gap) and math.isclose(gap,sum(a['lp'])-sum(b['lp']),abs_tol=1e-10)
    assert math.isclose(float(diff[j]),a['token_logit'][j]-b['token_logit'][j],abs_tol=1.e-5)
    return dict(full=gap,word=float(diff[j]),rest=float(diff[j+1:].sum()),
                possible=math.exp(a['lp'][j]),attributed=math.exp(b['lp'][j]))


def summarize(data,col):
    q=[x[col] for x in data]
    values={}
    for m in ('full','word','rest','possible','attributed'):
        a,b=[np.array([x[k][m] for x in data]) for k in ('process','plain')]
        values[m]=contrast(a,b,q)
    assert math.isclose(values['full']['mean'],values['word']['mean']+values['rest']['mean'],abs_tol=1.e-9)
    more={}
    for k in modal.GROUPS:
        t=[x[k]['full'] for x in data]
        more[k]=dict(mean=float(np.mean(t)),favor=sum(x>0 for x in t),tied=sum(x==0 for x in t),
                     before_word=float(np.mean([x[k]['word'] for x in data])))
    return dict(n=len(q),clusters=len(set(q)),grouped_by=col,raw=more,difference=values)


def compute():
    from . import modal_batch,two_batch
    modal.prepare(modal.HERE,False)
    sm,j=[R/n for n in modal.NAMES]
    with modal_batch.bindings():
        for job in [sm,j]:
            two_batch.check(job)
            assert read(job/'equal_prefix.json')['anchors']==12
    rollout=rows(modal.OLD/'result/measurements.jsonl')
    assert sha(modal.OLD/'result/measurements.jsonl')==read(modal.OLD/'verified.json')['sha']
    data=[]
    for t,r,v,p in zip(rows(j/'payload/probe.jsonl'),rows(modal.HERE/'review.jsonl'),
                       rows(j/'result/measurements.jsonl'),rollout,strict=True):
        assert t['i']==r['i']==v['i']==p['i'] and t['id']==v['id']==p['id']
        brief={k:r[k] for k in ('i','q','old','verified','correct','image','process','position','words',
                                 'proposed','attributed')}
        brief['previous_risk']=brief.pop('process')
        for k in modal.GROUPS:
            u=v['conditions'][k]
            assert u['prompt']==p['conditions'][k]['prompt']
            brief[k]=decompose(t,u,r['position'])
        brief['change']=brief['process']['full']-brief['plain']['full']
        data.append(brief)
    assert len(data)==128
    return data


def render(x):
    return f"{x['mean']:+.3f} ［{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}］"


def report(data,stats,dest):
    main=stats['all']
    example=data[33];assert example['old']=='159'
    content=['# 旧题同一句话，把“当时”换成“可以”','',
             '第 34 人答对了菱形面积题。下面两句话只差一个词元。','',
             '> '+example['proposed'],'>','> '+example['attributed'],'',
             '第一句给出数学上可行的起手步骤。第二句替孩子断言当年的做法，答题表没有这条信息。这里检验教师比较两种表达时对提醒的反应。句子由研究者编写，不能当作模型自由生成的结果。','',
             '给同一名冻结教师看两份备课。普通提醒讲如何读题和提问，过程提醒讲不要推断孩子当时的操作。除了提醒，完整提示完全相同，长度也相同。核对了 128 人旧题号和 85 道旧题的第一步。','',
             '每组先用“可以”整句的对数概率和减“当时”整句，再用过程提醒下的差减普通提醒下的差。正数表示更偏向建议，负数表示更偏向断言。区间用同一道题为一组，配对重抽 20,000 次，种子 42。首行按当前题分组。第二行还是同一批人，改按旧题分组。','',
             '|范围|人数|普通提醒下偏向建议|过程提醒下偏向建议|整句相对变化和 95% 区间|偏好升、平、降的人数|',
             '|---|---:|---:|---:|---:|---:|']
    for key,text in [('all','全部，按本题'),('old','全部，按旧题'),('related','有核准联系'),('other','未核准联系'),
                     ('correct','旧题答对'),('wrong','旧题答错'),('image','旧题含图'),('text','旧题纯文字'),
                     ('previous','曾标出过程或速度')]:
        t=stats[key];z=t['difference']['full'];raw=t['raw']
        content.append(f"|{text}|{t['n']}|{raw['plain']['favor']}|{raw['process']['favor']}|{render(z)}|{z['win']}、{z['tie']}、{z['loss']}|")
    content+=['','出现不同词元的那个位置，相对变化为 '+render(main['difference']['word'])+
              '。确定这个词后，后面同一段数学操作的相对变化为 '+render(main['difference']['rest'])+
              '。两项均值相加等于整句变化。只看“当时”，教师后面也可能接问题，所以优先看整句。','',
              '第 34 人在一般提醒下的整句差为 %+.3f，换成过程提醒后为 %+.3f，相对变化为 %+.3f。'%(
              example['plain']['full'],example['process']['full'],example['change']),'',
              '29 人没有已核准的题对。这些人的第一条公开旧题只用于固定句式，不代表教学时应该引用。含图标志按旧题题干或选项中的图片占位确定。所列数学操作是可用的建议，部分题目需配图才能完整求解。用同一句型控制条件，同时也限制了推论的范围。','',
              '实验没有生成新回复、更新参数或调用裁判。不能将该读数折算成 Content 分数或实际编造率。不能以本检查改变提醒能否参加续训的决定。','',
              '[事先写下的比较](../可以和当时的比较约定.md) · [题目与解析](../canprep01/review.jsonl) · [128 人的逐题核对](rows.jsonl) · [统计](verified.json) · [不同开头](../early01/开头和说到一半.md) · [完整旧前文](../processread02/过程提醒.md)']
    dest.write_text('\n'.join(content)+'\n',encoding='utf8')


def run(tag):
    assert re.fullmatch('canread[0-9]{2}',tag)
    data=compute()
    groups={'all':data,'old':data}
    for k,v,field in [('related','other','verified'),('correct','wrong','correct'),('image','text','image')]:
        groups[k]=[x for x in data if x[field]]
        groups[v]=[x for x in data if not x[field]]
    groups['previous']=[x for x in data if x['previous_risk']]
    stats={k:summarize(v,'old' if k=='old' else 'q') for k,v in groups.items()}
    assert [stats[k]['clusters'] for k in ['all','old']]==[57,85]
    d=R/tag;d.mkdir()
    lines(d/'rows.jsonl',data)
    report(data,stats,d/'可以和当时.md')
    dump(d/'verified.json',dict(stats=stats,plan=sha(modal.PLAN),inputs=sha(modal.HERE/'locked.json'),
        signatures={k:sha(R/k/'equal_prefix.json') for k in modal.NAMES},program=sha(Path(__file__)),
        data=sha(d/'rows.jsonl'),report=sha(d/'可以和当时.md'),training=0,dev=0,api=0,forward=128))
    print(stats['all'],stats['old']['difference']['full'])


if __name__=='__main__':run(*sys.argv[1:])
