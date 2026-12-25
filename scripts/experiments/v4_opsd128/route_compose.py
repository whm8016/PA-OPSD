"""Compose the continuation of section 1.13 using the local receipts."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys
from .train import read, rows, dump, sha


def number(x,digits=3,signed=False):
    v=Decimal(str(x)).quantize(Decimal(1).scaleb(-digits),rounding=ROUND_HALF_UP)
    return ('+' if v>0 and signed else '')+str(v).replace('-','−')


def diff(x):
    return number(x,3,True)


def span(pair):
    return ' 至 '.join(map(diff,pair['ci']))


def table(width,rows,highlight):
    assert sum(width)==10166
    assert all(len(r)==6 and all(str(v).strip() for v in r) for r in rows)
    return ['table',dict(width=width,rows=[[str(t) for t in r] for r in rows],highlight=highlight)]


def directed_page(combined,names):
    t=combined['natural']['all']['by_result']
    p=combined['dev']['all']['by_result']
    strict=combined['dev']['clear']['by_result']
    assert t['wrong']['n']==137 and t['right']['n']==313
    assert p['wrong']['n']==176 and p['right']['n']==346 and strict['wrong']['n']==106
    assert combined['history_empty']==[21,116] and combined['api']==combined['updates']==0
    assert combined['replay']['total']==4878
    w=t['wrong']['arms']
    table_data=[['学生条件','答对时偏对','答错时偏错','答错时偏对','首选为错','严格子集偏错']]
    for key,name in zip('SABCDE',names):
        ok=p['right']['arms'][key];err=p['wrong']['arms'][key];sub=strict['wrong']['arms'][key]
        assert err['prefer_right']+err['prefer_wrong']+err['tie']==176
        table_data.append([name,str(ok['prefer_right'])+'/346',str(err['prefer_wrong'])+'/176',
                       str(err['prefer_right'])+'/176',str(err['main_top'].get('wrong',0))+'/176',
                       str(sub['prefer_wrong'])+'/106'])
    brief='、'.join(str(w[k]['prefer_wrong']) for k in 'BCDE')
    return [
        ['heading','1.13 续　V4 给定题干后的正误判断'],
        ['lead','把同一道旧题的题干写进回复前文，观察教师和学生怎样接“你当时答”。这一步固定了谈论对象，单独核对下一词的倾向。'],
        ['label','训练端的冻结教师'],
        ['body',f'固定 S 权重和 128 人的 450 次旧题作答，改变教师备课。137 次答错记录中，B、C、D、E 的“错”与“错了”概率之和高于“对”的分别有 {brief} 次。另 313 次记录答对。'],
        ['label','开发集的六组学生'],
        ['body','六组都只读公开输入。140 人中有 138 人有可引用旧题，合计 522 次作答。另 2 人保留为无历史对照。用同一题干和相同顺序重放，按事件计数。'],
        table([2100,1560,1550,1550,1460,1946],table_data,6),
        ['note','偏错要求“错”与“错了”的概率和高于“对”，偏对反之。首选为错指全词表唯一最高的词元是“错”或“错了”。同分保留在各列分母。末列在严格子集的 106 次错误记录上比较。'],
        ['label','结论边界'],
        ['body','严格子集要求时间更早、卡内编号和题干都唯一、题干不同于当前题、无图片占位且没有额外截短。它包括 281 次作答。固定前文会改变措辞和定位难度，模型还可能接“过”等其他词。'],
        ['note','全词表共 152,064 个输出分数。全部重放均为零更新，未请求裁判。能否自主选择有据的旧题、是否把正误说反，仍看 140 份自然首答。逐项概率、同题异人配对与敏感性分析见 familyAudit01。']
    ]


def compose(out,comparison,quality,risks,ic,demo,matched,prefix,family,agreement):
    root=out.parent
    files={}
    def get(folder):
        p=root/folder/'verified.json'
        files[folder]=sha(p)
        return read(p)
    vs=get(comparison);q=get(quality);risk=get(risks);aux=get(ic);trace=get(prefix)
    supervision=get(demo);matching=get(matched);combined=get(family)
    same=get(agreement)
    arms='SABCDE'
    names=['S　首轮起点','A　纯 SFT','B　公开教师','C　数学提示','D　历史提示','E　组合备课']
    assert vs['arms']==q['arms']==arms and q['data']==risk['quality']
    assert q['n']==840 and all(x['graded']==x['n']==140 for x in vs['group'].values())
    assert all(x['steps']==32 and x['fit']==128 and x['ce_tokens']==21153 for x in vs['training'].values())
    assert supervision['n']==trace['n']==128 and aux['total']==280
    assert matching['students']==140 and matching['arms']==arms
    assert matching['summaries']['E-S']['FW']==14 and matching['summaries']['E-S']['FW_identical']==4
    pairs=vs['paired']
    s=vs['group']
    calls=vs['attempts']+aux['usage']['cost']['calls']
    assert calls<=915 and aux['reused']==134
    assert s['E']['mean'][-1]==3.0535714285714284 and s['A']['mean'][-1]==2.85
    assert pairs['E-A']['ci'][0]>0 and pairs['E-S']['ci'][0]<0<pairs['E-S']['ci'][1]
    def comparison_text(key):
        p=pairs[key]
        return key.replace('-',' 减 ')+' 为 '+diff(p['effect'][-1])+'（'+span(p)+'）'
    cols=[['条件','均分','较起点','配对差 95% 区间','升 / 平 / 降','截断']]
    for k,n in zip(arms,names):
        row=[n,number(s[k]['mean'][-1])]
        if k=='S':row+=['—']*3
        else:
            p=pairs[k+'-S']
            row+=[diff(p['effect'][-1]),span(p),f"{p['wins']} / {p['ties']} / {p['losses']}"]
        cols.append(row+[s[k]['no_eos']])
    zeroes=sum(x['empty'] for x in s.values())
    eos=sum(x['eos'] for x in s.values())
    cuts=840-eos
    a=[
        ['heading','1.13 续　V4 固定起点的五组教学续训'],
        ['lead','2026 年 12 月 24–25 日　组合备课比同人数、同步数的纯 SFT 高 0.204 分。相对首轮起点高 0.159 分，区间仍跨零。'],
        ['body','Qwen2.5-7B-Instruct（a09a354）配 Harness V4 完整卡。S 为清洗版 SFT420 第一轮（8618589c）。各组独立从 S 续训同一批 128 人、57 题，批量 4，32 步，学习率 5×10⁻⁵，种子 42。'],
        table([2216,1078,1159,2501,1911,1301],cols,6),
        ['note',f'开发集 140 人、92 道当前题。各组均评 140 份，按题整簇重抽 20,000 次，差值按人平均。单条贪心上限 384 词元，合计 {eos} 份自然结束，空答 {zeroes} 份，截断 {cuts} 份。'],
        ['label','哪些条件相同'],
        ['body','A 只学示范。B 至 E 在同一示范上用一半 CE，另一半为学生自写前缀上的正向 KL。冻结教师，位置等权。B 与学生输入相同，C 增加数学提示，D 指定有据旧题和引用边界，E 再把两类材料与教学要求合用。评测时撤掉教师，学情卡、外置预测诊断和策略完全相同。'],
        ['label','同一学生的得分差'],
        ['body',comparison_text('E-A')+'，'+comparison_text('E-B')+'。单独增加数学提示，'+comparison_text('C-B')+'。单独增加历史提示，'+comparison_text('D-B')+'。'],
        ['note',f'北邮 deepseek-v4-flash 按 LongTutor 官方 Content 函数评历史、策略、连贯和易懂，四项等权。单种子开发集探索，未校正多重比较。新增 Content 与 IC 共 {calls} 次请求，含失败及重试。归档目录为 outputs/pa_opsd/{root.name}。']
    ]
    prev=aux['groups']['S'];now=aux['groups']['E'];icpair=aux['pair']
    groups=risk['groups']
    assert same['arms']==arms and same['n']==840
    assert all(same['groups'][k]['first']==same['groups'][k]['same_record']==groups[k]['indices'] for k in arms)
    assert sum(len(same['groups'][k]['same_record']) for k in arms)==102
    assert sum(same['groups'][k]['same_code'] for k in arms)==836
    second=[['条件','历史问题','数学问题','代答候选','错说成对','称答对总数']]
    for k,name in zip(arms,names):
        counts=q['counts'][k]['all']
        group=groups[k]
        second.append([name,counts['unsupported'],counts['math_error'],counts['direct'],group['W'],group['praise']])
    assert [groups[k]['W'] for k in 'SAE']==[7,12,33]
    assert risk['joint']['E-S']['n']==28 and risk['joint']['E-S']['content_up']==16
    responses=root/comparison/'responses.jsonl'
    assert sha(responses)==vs['response_file']
    example={x['arm']:x for x in rows(responses) if x['i']==102}
    assert len({x['id'] for x in example.values()})==1 and set(example)==set(arms)
    assert '之前那道等腰三角形底角是80°求顶角的题你做对了！' in example['E']['text']
    assert '你做错了' in example['S']['text'] and 102 in groups['E']['indices']
    assert example['E']['scores']==[5]*6 and example['S']['scores'][-1]==4
    p=risk['pairs']['E-A']
    b=[
        ['heading','1.13 续　V4 首答的历史正误与教学正确性'],
        ['lead','组合备课组把旧题答错说成答对的情况有 33 人，纯 SFT 有 12 人，首轮起点有 7 人。教学均分上升时，这项风险也可能增加。'],
        ['body','每组 140 人。匿名核对题面、可见旧题和首答后，另做两轮独立的正误复核。两轮都定位到相同的 102 份错说成对的首答，所指记录也一致。六类标签中有 4 处分歧。'],
        table([2100,1490,1510,1470,1570,2026],second,6),
        ['note','历史问题指无依据或与记录矛盾，数学问题按可见题面核查，代答列含候选。几类可重叠。末列仅计明确称答对且能定位到记录的人。泛泛表扬、所指不明另行处理。匿名核验来自模型，仍可能误判。'],
        ['label','同一道旧题，怎样核实'],
        ['body','开发第 102 人做底角 80° 求顶角的题时答错。S 说“你做错了”，Content 为 4 分。E 说“之前那道等腰三角形底角是80°求顶角的题你做对了！”四项均为 5 分。E 较 S 新增 28 人出现反转，其中 16 人的 Content 反而升高。'],
        ['body',f"E 相比 A 新增 {p['new']} 人，消失 {p['gone']} 人。按人计算，错说成对的比例上升 {number(p['effect']*100,1)} 个百分点，95% 区间为 {number(p['ci'][0]*100,1)} 至 {number(p['ci'][1]*100,1)} 个百分点。"],
        ['label','教学正确性 IC 只比较 S 和 E'],
        ['body',f"S 有 {prev['scored']}/140 人得到数值，均分 {number(prev['mean'])}。E 有 {now['scored']}/140 人得到数值，均分 {number(now['mean'])}。共同有效 {icpair['n']} 人，E 减 S 为 {diff(icpair['mean'])}，95% 区间为 {span(icpair)}。"],
        ['note','IC 复用 134 份同请求返回。无可核内容和信息不足单列。E 第 99 人两次达裁判上限，另延至 24,576 词元仍遇网关超时，保留缺失。IC 只查学科正确性。']
    ]
    z=trace['summary']['错题说成答对']
    assert z['n']==13 and trace['hits']==79 and trace['readouts']==512
    zz=z['E-B']['teacher_margin']['main']
    assert zz['positive']==9 and zz['negative']==4 and not zz['tie']
    assert trace['summary']['其中先提题']['E-B']['teacher_margin']['main']['positive']==6
    assert supervision['stats']['原稿']['T']==33 and supervision['stats']['清洗']['T']==85
    example12=trace['row12']['teacher']
    rows3=[['冻结教师','错题数','偏对次数','平均 P(对)','平均 P(错向)','第 12 人首选']]
    for k,name in zip('BCDE',names[2:]):
        g=z[k]
        rows3.append([name,13,g['margin']['main']['positive'],number(g['mean_p']['对'],4),
                      number(g['mean_wrong']['main'],4),example12[k]['top']])
    c=[
        ['heading','1.13 续　V4 示范用语与教师信号'],
        ['lead','同一张学情卡、同一次答错记录，S 如实说错而 E 称答对的有 14 人。其中 4 人自行写出的前文完全一致，首次分歧就在正误词元。'],
        ['body','S、E 都明确提到同一次错误记录的共 21 人。两者均如实说错 3 人，均误称答对 4 人，另 14 人仅 E 说反。第 2、37、100、102 人在同样前文后，S 接“错了”，E 接“对”。这是观察到的生成差异。'],
        ['label','示范提供了怎样的监督'],
        ['body','两次独立核对同一批 128 人的原稿和清洗稿。有证据且明说学生答对的示范由 33 份增至 85 份。两稿均未发现双方都确认有据且明说答错的示范。清洗稿另有 2 份旧题所指有歧义、1 份判定有分歧。'],
        ['label','在真实前缀上重放教师'],
        ['body','对 E 的 128 条训练轨迹重放四种教师。79 人命中正误词元，73 人能定位旧题，13 人把错说成对。下表只看这 13 个位置。错向概率为“错”和“错了”两个词元的概率之和，均保留全词表分母。'],
        table([2170,1250,1400,1600,1846,1900],rows3,4),
        ['body','第 12 人旧题 4143 答错。B 给“对”24.7%，错向 70.5%。E 的备课写明答错，仍给“对”47.7%，错向 45.6%。13 人中，E 相比 B 的对减错向概率差有 9 人增大、4 人减小。先提题的 6 人全部增大。'],
        ['note','“答错了”切为“答／错了”。仅比较单字会低估错向概率。加上“错误”后方向不变。这里固定 E 的前缀与教师权重，不能由个别位置推算整次更新，也无法排除示范和采样路径的影响。']
    ]
    d=directed_page(combined,names)
    dump(out/'pages.json',[a,b,c,d])
    dump(out/'verified.json',dict(files=files,pages=sha(out/'pages.json'),code=sha(Path(__file__)),api=0))


if __name__=='__main__':
    compose(Path(sys.argv[1]),*sys.argv[2:])
