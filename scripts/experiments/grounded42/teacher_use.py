"""Explain the predeclared teacher contrasts with wording and actual state changes.
These checks are descriptive, use no development data, and never select training arms.
"""
import math,statistics,sys
import numpy as np
from . import R,SRC,read,rows,lines,dump,sha
from .compare import contrast
from .adapt import E
from .targets import guides
from ..tutor_harness20.design import encode,tokenizer

def ends_after_new_text(base, extended, seq, a, b, n):
    """Whether the last n tokens through target t occur in math and not in the old context."""
    assert 0 <= a < b <= len(seq) and n>0
    def grams(s):
        return {tuple(s[i:i+n]) for i in range(len(s)-n+1)}
    extra=grams(extended)-grams(base)
    return [t+1>=n and tuple(seq[t+1-n:t+1]) in extra for t in range(a,b)]


def detail(mask, delta):
    assert len(mask)==len(delta) and mask
    d=sum(delta)/len(mask)
    inside=[v for m,v in zip(mask,delta) if m]
    outside=[v for m,v in zip(mask,delta) if not m]
    def split(x):
        return dict(n=len(x),mean=statistics.mean(x) if x else None,contribution=sum(x)/len(delta))
    result=dict(overlap=split(inside),rest=split(outside),total=d)
    assert math.isclose(result['overlap']['contribution']+result['rest']['contribution'],d,abs_tol=1e-9)
    return result


def gap(x,y):
    nx,dx=x
    ny,dy=y
    return abs(nx/dx-ny/dy) if dx*dy else None


def state_diff(x,y):
    def recent(v):
        return [sum(u) for u in zip(*v['recent'])]
    return dict(success_gap=gap(x['eligible'],y['eligible']),recent_gap=gap(recent(x),recent(y)),
        leaf_gap=gap(x['leaf'],y['leaf']),leaf_availability_changed=bool(x['leaf'][1])!=bool(y['leaf'][1]),
        same_leaf_history=x['leaf']==y['leaf'],own=x['leaf'],substitute=y['leaf'])


def bundle(probe,check):
    v=R/probe;a=R/check
    lock=read(E/'locked.json')
    vals=read(a/'stats.json')
    assert vals['verified']==sha(v/'verified.json') and vals['source']==sha(a/'rows.jsonl')
    assert read(v/'verified.json')['sha']==sha(v/'result/measurements.jsonl')
    assert lock['boundaries']==sha(E/'boundaries.jsonl') and lock['probe']==sha(E/'probe.jsonl')
    assert sha(E/'conditions.jsonl')==read(E/'setup.json')['choices']
    assert read(R/'targets/state.json')['proof']==sha(R/'targets/stats.jsonl')
    states=rows(R/'targets/stats.jsonl');gold=guides()
    checked=rows(a/'rows.jsonl')
    records=[]
    for item,w,x,u,y in zip(rows(E/'probe.jsonl'),rows(E/'boundaries.jsonl'),rows(E/'conditions.jsonl'),
                            rows(v/'result/measurements.jsonl'),checked,strict=True):
        i=x['i']
        assert i==u['i']==item['i']==w['i']==y['i']==1+len(records)
        assert item['id']==w['id']==x['id']==u['id']==y['id']
        ps=x['prompts']
        cond=u['conditions']
        base,mathsrc=ps['clean'][-1]['content'],ps['math'][-1]['content']
        extra='本题数学核对（只供备课）\n'+gold[x['q']][1]+'可先这样问：'+gold[x['q']][2]
        assert mathsrc==base+'\n'+extra
        own=states[i-1];swap=states[x['swap']-1]
        assert own['q']==x['q']==swap['q']
        for key,s in [('state',own),('shuffled',swap)]:
            assert ps[key][-1]['content']==mathsrc+'\n'+s['text']
        for key in ['clean','math','state','shuffled']:
            assert cond[key]['prompt']==encode(ps[key]) and item['prompts'][key]==ps[key]
        t=item['target'];m=w['good'];l=m['start'];r=m['end']
        assert t[l:r]==m['token_ids'] and all(len(cond[k]['target']['lp'])==len(t) for k in cond)
        math=np.array(cond['math']['target']['lp'][l:r])
        old=np.array(cond['clean']['target']['lp'][l:r])
        diff=(math-old).tolist()
        arms=y['arms']
        add=arms['state']['question']-arms['math']['question']
        changed=arms['state']['question']-arms['shuffled']['question']
        case=dict(i=i,q=x['q'],other=x['swap'],is_swap=x['different'],gap=state_diff(own,swap),
                  question=m['fragment'],mathtext=extra,ask=gold[x['q']][2],delta=diff,
                  math=float(np.mean(diff)),add=add,swap=changed,masks={},words={})
        assert case['is_swap']==(i!=x['swap'])
        assert abs(case['math']-arms['math']['question']+arms['clean']['question'])<1e-10
        for n in [3,4,6]:
            mask=ends_after_new_text(cond['clean']['prompt'],cond['math']['prompt'],t,l,r,n)
            case['masks'][str(n)]=mask
            case['words'][str(n)]=detail(mask,diff)
        records.append(case)
    assert len(records)==128 and sum(x['is_swap'] for x in records)==101
    return records,vals


def vs_zero(cases,value):
    a=np.array([value(t) for t in cases])
    return contrast(a,np.zeros_like(a),[t['q'] for t in cases])


def aggregate(rs,vals):
    base=vals['panel']['all']['pairs']
    for k,x in [('math','math-clean'),('add','state-math'),('swap','state-shuffled')]:
        assert abs(vs_zero(rs,lambda t:t[k])['mean']-base[x]['question']['mean'])<1e-10
    out={}
    for n in ['3','4','6']:
        data=[t['words'][n] for t in rs]
        groups={}
        for tag in ('overlap','rest'):
            vs=[t for t in rs if t['words'][n][tag]['n']]
            groups[tag]=dict(people=len(vs),tokens=sum(t[tag]['n'] for t in data),
                  contribution=vs_zero(rs,lambda t:t['words'][n][tag]['contribution']),
                  within=vs_zero(vs,lambda t:t['words'][n][tag]['mean']) if len({t['q'] for t in vs})>1 else None)
        pairs=[t for t in rs if t['words'][n]['overlap']['n'] and t['words'][n]['rest']['n']]
        if len({t['q'] for t in pairs})>1:
            groups['both']=vs_zero(pairs,lambda t:t['words'][n]['overlap']['mean']-t['words'][n]['rest']['mean'])
        assert groups['overlap']['tokens']+groups['rest']['tokens']==sum(len(t['delta']) for t in rs)
        assert abs(sum(groups[k]['contribution']['mean'] for k in ('overlap','rest'))-base['math-clean']['question']['mean'])<1e-10
        out[n]=groups
    changed=[x for x in rs if x['is_swap']]
    choices={'all':rs,'changed':changed,'different_leaf':[x for x in changed if not x['gap']['same_leaf_history']],
             'one_leaf':[x for x in changed if x['gap']['leaf_availability_changed']],
             'both_leaf':[x for x in changed if x['gap']['leaf_gap'] is not None],
             'recent_half':[x for x in changed if x['gap']['recent_gap']>=.5],
             'any_tenth':[x for x in changed if x['gap']['success_gap']>=.1]}
    checks={}
    for group,sub in choices.items():
        summary=dict(n=len(sub),q=len({x['q'] for x in sub}))
        if sub:
            for name in ['success_gap','recent_gap','leaf_gap']:
                z=[x['gap'][name] for x in sub if x['gap'][name] is not None]
                summary[name]=dict(n=len(z),mean=statistics.mean(z) if z else None)
            for k in ('math','add','swap'):
                ls=[x[k] for x in sub]
                summary[k]=dict(avg=statistics.mean(ls),absolute=statistics.mean(map(abs,ls)),
                                median_absolute=statistics.median(map(abs,ls)),min=min(ls),max=max(ls),
                                positive=sum(t>0 for t in ls),negative=sum(t<0 for t in ls))
        checks[group]=summary
    return dict(lexical=out,state=checks,main=base['math-clean']['question'])


def render(rs,out,summary):
    d=summary['state'];w=summary['lexical']
    def num(x):return ('%+.4f'%x).replace('-','−')
    def txt(x):return str(x[0])+'/'+str(x[1])
    def ci(a):return num(a['mean'])+'（'+num(a['ci'][0])+' 至 '+num(a['ci'][1])+'）'
    main=summary['main']
    src=['# 给教师一条提问范例，和给他这个人的统计，作用一样吗',
      '这是看完固定 128 人零更新前向后做的解释性分析。每一项都在同一份修订稿的真实上文下，看教师给审核稿末问原词的平均自然对数概率，每人先平均。数值越高，教师越容易照这个句子往下写。它不是开发集分数，也不反映学生学会了多少。',
      '## 教师有没有直接见到相似写法',
      '数学信息同时给出核准关系和第一问的例句。加入这两项后，教师对 128 份末问的变化为 '+ci(main)+'。括号为 57 道题整簇配对重抽的 95% 区间，种子 42，重抽 20,000 次。要检查增加的概率是否集中在新提示里已经写过的表达上。',
      '对末问每个位置，连同它之前的词元截出一段。整段在新教师输入中逐词出现、又不在原输入中，记为出现过。用完整提示的实际词元，原样保留标点和数字。末问共 '+str(sum(len(x['delta']) for x in rs))+' 个位置，连续 3、4、6 个词元分别报告。中间两列把每人两类位置的增量都除以此人末问的总长度，再跨人取平均，因此两列加起来等于全体原变化。没有该类位置的记零。','',
      '|连续词元|有新匹配人数 / 128|匹配位置数|匹配位置贡献|其余位置贡献|两类位置均有的人数|同人两类均值之差|',
      '|---:|---:|---:|---:|---:|---:|---:|']
    for k,g in w.items():
        a,b=g['overlap'],g['rest']
        src.append(f"|{k}|{a['people']}|{a['tokens']}|{num(a['contribution']['mean'])}|{num(b['contribution']['mean'])}|{g['both']['n']}|{ci(g['both'])}|")
    t=rs[108]
    src+=['','第 109 人的教师提示写着“'+t['ask']+'” 修订稿最后一问是“'+t['question']+'” 两者关注同一数量关系，也有相同措辞。加入数学提示后，此人末问变化为 '+num(t['math'])+'。','',
      '最后一列只取两类都出现过的学生，各类先除以自己的词元数再作差。匹配位置与其他位置的难度、句中位置和词频不同。词串复现和数学理解不能由这项分析分开。例句与数学关系同时给出，需单独去掉例句作对照才能归因。',
      '## 换一个做同题的人，新增统计有没有真的换掉',
      '将同题的新增学情统计循环移动一位。原卡、旧备课、数学提示、用法指令与末问前文都固定。27 名学生的题只有本人，没有换人。下表先列 128 人，再看真正变化的 101 人。填写差值前先对回本人和替代者的逐条记录。换人不进入训练、开发生成和裁判。','',
      '|范围|人数|题数|增加本人统计和指令|本人减换人|先取绝对值再平均|本人较高 / 较低|',
      '|---|---:|---:|---:|---:|---:|---:|']
    for label,k in [('全部','all'),('真正换人','changed'),('同细知识点记录的分子或分母变了','different_leaf'),
             ('只有一人有同细知识点记录','one_leaf'),('两人都有同细知识点记录','both_leaf'),
             ('最近正确率相差至少一半','recent_half'),('全史正确率相差至少十个百分点','any_tenth')]:
        v=d[k]
        if not v['n']:continue
        t=v['swap']
        src.append(f"|{label}|{v['n']}|{v['q']}|{num(v['add']['avg'])}|{num(t['avg'])}|{t['absolute']:.4f}|{t['positive']} / {t['negative']}|")
    t=rs[11];sw=d['changed'];assert t['i']==12 and t['other']==25
    src+=['','同题第 12 人在这个细知识点上为 '+txt(t['gap']['own'])+'，第 25 人为 '+txt(t['gap']['substitute'])+'。只换这段备课时，第 12 人实际末问的“本人减换人”为 '+num(t['swap'])+'。近期正确率按最后三个时刻合并算。不同子组可重叠。','',
      f"对真正换人的 101 人，增加本人统计和用法指令，逐人先取绝对值的平均变化为 {sw['add']['absolute']:.4f}。保留指令、只把统计换成另一人的，这个数是 {sw['swap']['absolute']:.4f}。后者同时受统计内容和分词长度影响。不能据此判断学生侧原有学情卡的作用，也不排除教师在其他续写位置用到了新增信息。",
      '同一道题的末问通常指向相似的数学步骤。真实学情也许改变了教师愿意给的提示深度，而标准末问只有一种。要检验这一点，可为同一道题先写难度有别的两种合格提示，比较仅换历史后偏好有没有按预定方向反转。','',
      '[全部 128 人](rows.jsonl) · [汇总](summary.json) · [主分析](../check01/stats.json) · [检查程序](../../../../scripts/experiments/grounded42/teacher_use.py)']
    return '\n'.join(src)+'\n'


def main(probe,check,tag):
    assert probe=='probe_fit01' and check=='check01' and tag.isalnum()
    records,vals=bundle(probe,check)
    s=aggregate(records,vals)
    text=render(records,tag,s)
    d=R/tag;d.mkdir()
    lines(d/'rows.jsonl',records)
    (d/'数学提示和换人.md').write_text(text,'utf8')
    s.update(check=sha(R/check/'stats.json'),probe=sha(R/probe/'verified.json'),records=sha(d/'rows.jsonl'),
             report=sha(d/'数学提示和换人.md'),source=sha(SRC/'teacher_use.py'),train=0,api=0,post_hoc=True)
    dump(d/'summary.json',s)
    print(text)
if __name__=='__main__':main(*sys.argv[1:])
