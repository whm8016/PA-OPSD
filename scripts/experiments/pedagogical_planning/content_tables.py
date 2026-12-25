"""Readable denominators, raw judge dimensions, interval endpoints, and guardrail audits."""
from .common import *
from .paired import CONTRAST
NAMES=dict(zip(ALL,['原部署','全员先问','全员先提示','总体状态','本人状态','错配状态']))
METRIC=dict(zip(FIELDS,['历史利用','策略契合','连贯性','理解与难度','总体分','前四项均分']))
GROUP={'all':'全部开发学生','strict':'严格时序','switch_total':'相对总体改变动作','switch_other':'相对错配改变动作',
 'strict_switch_total':'严格时序且相对总体改变动作','strict_switch_other':'严格时序且相对错配改变动作',
 'AH':'先问和先提示都实现','other_action':'其余动作组合','image':'含图题','text':'文字题','support':'有局部记录','no_support':'无局部记录'}
def fmt(v):return '—' if v is None else f'{v:.4f}'
def band(l,h):return fmt(l) if abs(h-l)<1.e-10 else '['+fmt(l)+', '+fmt(h)+']'
def estimate(s):return band(s['lower'],s['upper'])
def ci(s):return band(*s['ci'])
def table(columns,values):
    a=['| '+' | '.join(str(v) for v in c)+' |' for c in [columns,['---']*len(columns)]+list(values)]
    return '\n'.join(a)
def section(title,content):
    return '\n\n'.join(['## '+title]+content)
def run(out,paired,check,extra,history,refs):
    meta=load(pin(paired));sc=load(pin(check));z=load(pin(extra))
    labels=load(pin(history,'groups.json'));old=load(pin(refs,'groups.json'))
    a=load(pin('decision_review01'))['splits']
    risk=load(pin(extra,'risk.json'))
    people=rows(pin(paired,'samples.jsonl'))
    assert meta['inputs'][2]==check and z['inputs']==[paired,history,refs]
    report=['# 历史状态选择教学动作的完整对照表',
       '2026-12-18。LongTutor 固定诊断下的 Content 单项，满分 5。相同学生的固定动作稿只评一次。后三种策略依照评分前的 choices03 选择。各分项表按成功评分列均值，最后一列把每个缺失保留在全分母中取 1 到 5。总体分由裁判直接给出，和四项均分不同。',
       '配对差均为本人减参照。只要两者选中同一正文，该人的差必为零，即使该稿缺分。区间按题簇抽样 50,000 次，种子 1218，整簇进入再对学生等权。98.33% 区间对三项主比较做 Bonferroni 校正。全员先问、全员先提示与各子组是补充对照，未按所有分项和子组同时校正。分数缺失时，区间取下界重抽的低分位与上界重抽的高分位。各表四舍五入到四位。']
    results=[]
    for key,title in GROUP.items():
        f=paired
        if not (F/f/(key+'.json')).exists():continue
        r=load(pin(f,key+'.json'));n=r['n']
        t=title+f'（{n} 人，{r["clusters"]} 个题簇）'
        block=[]
        if key in a:
            y=a[key]
            block.append('两稿依次达到 A 和 H 的有 '+str(y['split'])+' 人。第一处决定依次为'+ '、'.join(f'{k} {v} 人' for k,v in y['joint'].items())+'。')
        vals=[]
        for name in ALL:
            m=r['arms'][name];scores=m['stats']
            vals.append([NAMES[name],f"{m['valid']}/{n}",'—' if name=='original' else m['asks']]+
                 [fmt(scores[v]['observed']) for v in FIELDS]+[estimate(scores['overall_score'])])
        block.append(table(['策略','有效','选先问']+list(METRIC.values())+['总体分全分母'],vals))
        diffs=[]
        for name in CONTRAST:
            d=r['deltas']['own-'+name];s=d['stats']['overall_score']
            assert sum(s[k] for k in ('positive','tied','negative','missing'))==n
            diffs.append([NAMES[name],d['distinct_slot'],s['positive'],s['tied'],s['negative'],s['missing'],estimate(s),ci(s)])
            for dim in FIELDS:
                results.append(dict(group=key,n=n,clusters=r['clusters'],contrast='own-'+name,dimension=dim,**d['stats'][dim]))
        block.append(table(['本人减下列参照','不同稿','胜','平','负','不定','总体分差','98.33% 区间'],diffs))
        if key in ('all','strict','switch_total','switch_other'):
            block.append(table(['本人减下列参照']+list(METRIC.values()),[[NAMES[k]]+
               [estimate(r['deltas']['own-'+k]['stats'][field]) for field in FIELDS] for k in CONTRAST]))
        if key in labels:
            values=[]
            for name in ALL:
                d=labels[key][name]
                values.append([NAMES[name]]+[d['math'].get(k,0) for k in 'MEZU']+
                      [d[k] for k in ['leak','repeat','trace','cut','numbered_rows','conflict_rows']]+[d['scope'].get('absent',0)])
            block.append(table(['策略','M','E','Z','U','报答案','重复','推测过程','未见终止符','有题号的稿','明说正误冲突的稿','不存在的题号引用'],values))
        report.append(section(t,block))
    detail=[]
    for k in ALL:
        o=old[k];l=labels['all'][k];detail.append([NAMES[k],l['explicit'],l['visible'].get('verified',0),l['visible'].get('conflict',0),
           l['visible'].get('unavailable',0),o['mentions']]+[o['knowledge'].get(c,0) for c in 'CDUW']+
           [o['time_just'],o['day_or_more'],o['week_or_more']])
    report.append(section('历史题号、正误和旧题内容',[
      '明说是点出题号并明确说对或错。按每稿、每个旧题及断言种类去重。可见指原提示卡内，C 能由旧题支持，D 有可核的矛盾，U 缺图或有歧义，W 没说具体内容。最后三列只统计把“刚才”明确指向旧题的陈述，按卡片时间计算。仅记录间隔，不把相隔一天等同于自动判错。',
      table(['策略','明说','吻合','冲突','不可见','可见引用','C','D','U','W','刚才','≥1天','≥7天'],detail),
      '新题正文的 M 表示存在可核且合理的数学步骤，E 有明确错误，Z 无可核新判断，U 无法判定。M 不能证明完整解答正确。旧题内容 D 与正文 E 可以重叠。T 类归因即便有正确记录也不能推出。单名审阅者，语气可能暴露动作。区分隐藏分组后的读稿和官方评分。']))
    q=load(pin(paired,'within_question.json'));a0=load(pin(extra,'allocation.json'))
    report.append(section('同题内打乱分配',[
       f'涉及 {q["n"]} 人、{len(q["q"])} 道题。保持题内先问人数，逐题均匀重排，比较本人分配与打乱期望。共有 {a0["allocations"]:,} 种整体分配，精确计算不低于本人方案的比例为 {band(*a0["at_least_as_good"])}。这一比例是同一批开发数据的描述，不是随机试验的因果检验。',
       table(['指标','本人减打乱期望','题簇区间'],[[METRIC[k],estimate(s),ci(s)] for k,s in q['stats'].items()]),
       table(['当前题','人数','先问比例','总体分差','前四项均分差'],[[v['q'],v['n'],fmt(v['ask_fraction']),band(*v['overall']),band(*v['four'])] for v in q['q']])]))
    m=load(pin(extra,'mechanism.json'));direction=[]
    for ref in ('total','other'):
        for k,title in [('ask','改为先问'),('hint','改为先提示'),('AH','两动作到位'),('not_AH','其余')]:
            g=m[ref+'_by_direction'][k]
            direction.append([NAMES[ref],title,g['n'],g['AH'],g['wins'],g['ties'],g['losses'],g['missing'],
                band(*g['details']['diff'][ref]) if g['n'] else '—'])
    report.append(section('动作切换方向与机会',[
      table(['原策略','分组','人数','AH','胜','平','负','不定','本人减原策略'],direction),
      '同一参照下，按切换方向和按动作是否到位是两种不同分组，不能把四行相加。以下事后较好分只衡量两份实稿评分中存在的选择空间，受单次裁判噪声影响。它使用了结果，不能部署，也不用于重新挑策略。',
      table(['组别','本人减较好统一策略','每人事后选高分','事后选高分减较好统一策略','事后选高分减本人'],[[GROUP[k]]+[band(*m[k][f]) for f in ['own_minus_better_fixed','score_peeking_upper','oracle_minus_fixed','oracle_minus_own']] for k in groups(people)])]))
    unknown=[[v[2],v[0],NAMES[v[1]]] for v in z['missing']]
    report.append(section('评分留痕',[
       f'共 {sc["attempts"]} 次尝试，{sc["valid"]} 份有效，{sc["missing"]} 份缺失。逐项离线回放 {sc["replayed"]} 份有效分。对总体分枚举 {z["completions"]} 种补全，复核 {z["checks"]} 个全分母区间端点对。缺失位置如下表。',
       table(['请求位','开发学生索引','条件'],unknown),
       f'固定上游提交 `{sc["upstream"]}`。北邮网关 `{sc["endpoint"]}`，模型 deepseek-v4-flash。共报告 {sc["usage"]["prompt_tokens"]:,} 个输入词元、{sc["usage"]["completion_tokens"]:,} 个输出词元。单轮、零重试，复核阶段不发请求。']))
    dump(out/'samples.jsonl',results);text(out/'全分母对照表.md','\n\n'.join(report)+'\n')
    write(out/'verified.json',dict(n=len(people),contrasts=len(results),sources=[paired,check,extra,history,refs],api=0))
    print(len(results),'contrast entries')
