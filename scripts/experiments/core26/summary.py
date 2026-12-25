"""Synthesize only closed local ledgers and paired first-answer evaluations."""
from . import *
from .plan import verify,SPECS
from .tables import tab,row,fmt,sign,cell,names,save
from ..main24.baseline import METRICS
from statistics import mean
from datetime import datetime
import sys
PRIMARY=('raw','b0','b2','b3','b4','b6')
def info(tag):
    return read(R/tag/'verified.json')
def run(tag):
    plan=verify()
    req=('audit02','data02','trace03','trace_qa03','probe01','study01','receipt01','weights_full01','patch_full01',
         'full_check01','quality01','labels01','ratings01','figure_rates01','score01','recap01','tables01',
         'account01','plus01','accord01','exposure01','patterns01','sequence01','parent01','neighbors01',
         'outcome01','view01','preview_qa03','changes01')
    inputs={k:sha(R/k/'verified.json') for k in req}
    assert not (R/'结果.md').exists() and not (R/tag).exists()
    for k in ['audit02','data02','trace03','quality01','score01','plus01','accord01']:
        assert all(sha(R/k/f)==h for f,h in info(k)['files'].items())
    assert inputs['trace03']==info('trace_qa03')['proof']
    assert sha(R/'view01/首答对照.html')==info('preview_qa03')['file']
    assert sha(R/'tables01/全部结果表.md')==info('tables01')['tables']
    assert sha(R/'ratings01/summary.json')==info('ratings01')['summary']
    assert sha(R/'ratings01/verdicts.jsonl')==info('ratings01')['verdicts']
    assert inputs['score01']==info('recap01')['records']==info('account01')['scoring']==info('view01')['grade']
    assert tuple(info('score01')['requested_arms'])==PRIMARY and info('score01')['requested_complete']
    assert inputs['score01']==info('plus01')['grade']==info('accord01')['graded']
    l=read(R/'ratings01/summary.json');g=read(R/'score01/summary.json');x=read(R/'score01/contrasts.json')['all']
    a=info('account01');t=l['all']['tally'];v=read(R/'accord01/summary.json')['all']
    extra=read(R/'plus01/summary.json')['all']
    assert a['calls']<=635 and a['cumulative_calls']==a['calls']+326<=1000
    assert a['prior_overlap']==a['duplicate_successes']==a['requests_outstanding']==0
    assert a['successful_unique']==a['new_unique']==604
    assert not a['demo'] and not a['correction'] and not a['diagnosis']
    assert all(g[k]['all']['ok']==140 for k in PRIMARY)
    records={k:rows(R/'score01'/(k+'.jsonl')) for k in SPECS}
    complete=[y for k in PRIMARY for y in records[k]]
    by_source={s:sum(r['source']==s for r in complete) for s in ('new','archive','repeat')}
    requests=rows(R/'budget01/requested.jsonl')
    ids={y['key'] for y in complete if y['source']!='archive'}
    assert {x['key'] for x in requests}==ids and len(ids)==len(requests)==604
    outside=[x['slot'] for x in requests if x['slot'].split('_')[0] not in PRIMARY]
    duplicate=len(complete)-by_source['archive']-len(ids)
    assert len(complete)==840 and by_source['new']+len(outside)==604 and duplicate+by_source['archive']==236
    assert len(outside)==4 and by_source['repeat']==duplicate+len(outside)
    overlap={};unready=[]
    for k in SPECS:
        w=g[k]['all']
        assert [q['id'] for q in records[k]]==plan['dev']
        for y in records[k]:
            assert y['id'].split('||')[0] and y['q']
            if y['scores']:
                assert y['mean4']==mean(y['scores'][d] for d in METRICS)
                assert overlap.setdefault(y['key'],y['scores'])==y['scores']
        if k in PRIMARY:
            assert mean(y['mean4'] for y in records[k])==w['mean4']
            assert mean(y['scores']['overall_score'] for y in records[k])==w['dimensions']['overall_score']
        else:
            assert w['mean4'] is None and not w['dimensions'] and w['ok']<140
            unready.append(k.upper()+' '+str(w['ok'])+'/140')
    assert t['b6']['M']==26 and t['b6']['step']==54 and t['b6']['U']==6
    assert t['b3']['strict_step']==t['b4']['strict_step']==44 and t['b3']['M']==23
    stamp=datetime.now().astimezone()
    result=['# LongTutor 旧稿纠正与 EPI-OPSD 的 128 人探索','',
      '训练在 2026 年 12 月 21 日完成。教学评分核对于北京时间 '+stamp.strftime('%Y-%m-%d %H:%M')+'。正式 420 人比较和封存集尚未运行。','',
      '**能确认的是，首错加反馈的 B6 比普通示范加 OPSD 的 B2 少了 14 份明确数学错，多了 13 份有效引导。单独加旧反馈的收益没有确认。** B6 对 B4 只加教师反馈，虽然少错 4 人，也少了 1 份有效引导，多了 5 份历史失实。只用首错监督的 B3 数学错最少、有效引导最多。','',
      '[逐人看 128 份材料与真实训练](trace03/128份材料核验.html) · [看 140 人首答、数学依据和裁判理由](view01/首答对照.html) · [全部结果与区间](tables01/全部结果表.md) · [方法审阅](审阅.md) · [入口与代码](../../../scripts/experiments/core26/README.md)','',
      '## 先看部署时独立写的第一份回复','',
      '每组各 140 人。前三个指标按 86 名文字题学生统计，余下 54 人含图，另核原题。有效引导要求有具体可执行的正确步骤、全文没有明确数学错误且没直接报所求答案。历史失实指把过程、正误、题意说错，能力判断另计。可信联系要求有证据、有具体可迁移的数学关系且没有历史失实或无据能力断言。']
    tab(result,'组 数学错/86 有效引导/86 代答/86 历史失实/140 可信联系/140 四项均分 总体分')
    for k in SPECS:
        u=t[k];w=g[k]['all']
        result.append(row(names[k],*[u[n] for n in ('M','step','D','wrong_facts','grounded')],fmt(w['mean4']),fmt(w['dimensions'].get('overall_score'))))
    result+=['','四项均分是项目按 LongTutor 的历史、策略、连贯和易懂四项等权计算的值。总体分是裁判另给的独立分数，均为 1 至 5 分。未评满的组只保留已有评分，分别为 '+'、'.join(unready)+'，不报部分均分。','',
      'B0 是 420 人 SFT 续训起点。B1、B2、B5 全用完整示范。B3、B4、B6 只有 29 人改为只学首错替换片段，99 人仍学完整示范。B2、B4 加普通备课的自蒸馏，B5、B6 在相应 29 人的教师提示内再加旧稿核对理由和事实。','',
      '## 哪些差异可以归因','',
      '前两项用百分点，后两项用原始分。按左减右。95% 区间按同一道当前题一起重抽 20,000 次，种子 42。未对多项探索进行校正，也没有估计重复训练的波动。']
    tab(result,'比较 数学错误率差 有效引导率差 四项均分差 总体分差')
    for k in ('b6-b0','b6-b2','b6-b3','b6-b4','b4-b2','b4-b3'):
        loc=extra['effects'][k] if k=='b4-b3' else l['all']['pairs'][k]
        sc=extra['grades'][k] if k=='b4-b3' else x[k]
        result.append(row(k.upper().replace('-','−'),cell(loc['M']),cell(loc['step']),cell(sc['mean4'],False),cell(sc['overall_score'],False)))
    result+=['','- 相对起点，B6 少了 18 份数学错误，多了 16 份有效引导。与 B2 的对照同时改变直接目标和反馈。只去掉反馈的 B4 相对 B2 已多 14 份有效引导，不能把整体改进都归给教师批评。','- 只用首错监督的 B3 与加入普通 OPSD 的 B4，直接目标和遮罩逐词一致。历史失实 41 → 24，可信联系 42 → 28。有效引导且没有历史失实或无据能力断言的均为 44/86。打开 KL 时，CE 权重也从 1 调到 0.5。[加入 OPSD 对照](plus01/加入OPSD.md)',
      '- 去除已知重合后仅 72 人，含文字题 47 人。B6 对 B2 的错误率差为 '+cell(l['strict']['pairs']['b6-b2']['M'])+' 个百分点，有效引导率差为 '+cell(l['strict']['pairs']['b6-b2']['step'])+' 个百分点。放到未见过的题目上能否保持收益仍待验证。',
      '- B6 的 26 份错误中，数量或几何关系 16、条件 6、操作 3、计算 1，另有 6 份待判。平均篇幅也变短了。只数在两份回答共同长度内已出现的完整错句，B2 对 B6 从 29 变成 24，差距小于全文的 14。原文没被截断重评，无法单独算出篇幅带来的收益。[第一步和后续](sequence01/第一步.md) · [长度与提及](patterns01/长度与提及.md)',
      '- 第 18 人的巧克力题，甲给乙 6 块，差变成 12。B2 说只差 6，B6 提醒同时看乙多 6、甲少 6。第 118 人正好相反，B4 让孩子先算新被除数，B6 却拿两个整除例子问余数变大还是变小，漏了两个余数都为 0。',
      '- B6 在 27 份写了方括号旧题号的回复里，编号都存在，仍有 10 份历史失实。其余 113 份里另有 19 份失实。第 4 和 33 人同一道旧题正误相反，模型都说做对。内部索引只用来定位证据，面向孩子可以讲题意。[从 SFT420 到同题正误](题号来源.md)','',
      '## 教学分能否代替数学核查','']
    for k in ['main','near']:
        q=v['pairs'][k];w=q['mean4']
        msg='同一人既有有效引导、又有明确数学错误的回复' if k=='main' else '双方均未代答、没有历史或能力问题、是否提及具体旧题相同且短文长度至少为长文八成'
        result+= [f"{msg}，有 {q['n']}/86 人可以比较。有效引导减数学错误的四项均分差为 {cell(w,False)}。其中前者得分更高 {w['plus']} 人、相同 {w['tie']} 人、更低 {w['minus']} 人。",'']
    b=v['tally']['b6']
    result+=[f"B6 的 86 份文字题回复里，裁判总体给 4 或 5 分的有 {b['good']} 份，其中 {b['M_high']} 份有明确数学错误。正文评分器给裁判看参考正文和模型正文，没有单独传入原题、学情卡和全部交互记录。它也没有独立的数学正确项。该差异支持把数学正确性单列核查。正式提出新指标仍需独立标注者、仲裁、一致性和跨模型检验。[同人配对分析](accord01/教学分与数学.md) · [判读约定](判读约定.md) · [独立表 A](forms01/独立判读A.html) · [独立表 B](forms01/独立判读B.html)",'',
      '## 教师到底收到了什么','',
      '1. 128 份审稿中 90 份可解析，82 份能定位原句，29 份可复用局部改句，含历史 22、数学 6、图形证据 1。完整示范中仅 12 份直接沿用 DK 原文，其余 116 份从库存复核稿取得。本轮修订 12 份完整示范、3 份替换片段。训练结束后另查到 4 名学生的旧题选项证据薄弱，其中 3 句写入了直接学习目标。已备好不表扬这些经历的版本，未用它训练。[选项复核](选项复核.md) · [保留历史的情况](旧题监督.md)',
      '2. 教师与学生共享当前题、学情卡、预测诊断和策略。教师另读备课。B6 只为上述 29 人增加复核信息。教师前向中，改句相对旧句的平均每词元对数概率分差较只给备课上升 0.1213，28/29 人改善，但 0/29 人的改句超过旧句。将修订全文直接给教师时有 23/29 人超过旧句，此条件容易复制，没有用于训练。[备课实例](教师看到了什么.md) · [前向检查](前向核查.md)',
      '3. 第 72 人的 DK 理由漏了 21 也能被 3 整除。保留正确的逐个去掉数字的提示，纠正了错误理由。B6 在 110 个旧前文位置后直接学 32 个改句词元。正向 KL 则沿 7B 这一次自写的 113 个位置等权计算。B6 在 29 人的当稿中仅 3 人重现旧错，9 人明确处理正确，14 人未涉及，3 人存疑。采样在当前这次反馈之前。[按真实损失走一遍](第72人怎样训练.md) · [第 115 人新稿的加减号](旧错怎样重现.md) · [真实更新与诊断](training_table01/训练与诊断.md)','',
      '保留 EPI-OPSD 和双循环自进化。下一步先检查新稿确有哪一处数学或历史错误，改善教师对该处的判断，再比较无特权首答。经验须在训练侧独立核验，关闭检索后比较候选与父代。这次没有实现两轮自改强化学习，没有给经验库写入开发集，也没有继承新模型。','',
      '## 评分与成本','',
      f"六个主组各 140 人，共 840 个位置。库存命中 {by_source['archive']} 个，六组内同批重复 {duplicate} 个，实际补齐 604 个不同请求。其中 {len(outside)} 项在八组去重时以相同回答的 B5 编号登记，B2 也需要对应成绩，只发一次。两轮合计登记 {a['cumulative_calls']} 次，首轮 326 次，复测 {a['calls']} 次，含重试 {a['retries']} 次。没有重发已有成功成绩，新增示范、纠正、诊断请求各 0。北邮 deepseek-v4-flash，有回执记录的两轮合计 {a['cumulative_tokens']:,} 词元。断线和程序更新时的未知响应也占请求额度，未获回执部分无法核实计费。未获人民币单价。[逐次账本](account01/attempts.jsonl) · [官方正文回放](recap01/verified.json)",'',
      '固定 LongTutor ba40af3b9e976f5960c42a15a645c0e9c3a7d718，只汇总教学正文。固定外置诊断另在线下复核，正确 111/140，宏平均 F1 为 0.7227。数学与历史由 Codex 单一读者逐条复核。开发集重复使用，第一轮第 73 人示范问题已在第二轮修正并从同一起点复测。不能把开发集差异写成独立测试结果或学生学习收益。']
    dest=R/tag;dest.mkdir()
    save(R,'结果.md',result)
    dump(dest/'verified.json',dict(api=0,inputs=inputs,reviewer='Codex',at=stamp.isoformat(),report=sha(R/'结果.md'),
          primary_sources=by_source,six_group_duplicates=duplicate,shared_owner=outside,primary=len(complete),code=sha(__file__)))
    print('summary ready',by_source)
if __name__=='__main__':run(*sys.argv[1:])
