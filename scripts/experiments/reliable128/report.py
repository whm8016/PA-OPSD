"""Generate a local, evidence-linked account only after the frozen two-pass material check."""
from . import *
from .appendix import (LABEL,NAMES,GROUP,tab,render,history,tables_page,cases_csv,blind_page)
from .admission import verify_file
from .natural import page as triage_page
from .count import has
from datetime import datetime,timezone,timedelta
from collections import Counter
import csv,sys,re
D=R/'final01'

def case(n,t=0):
    return f'[第 {n} 人](逐人对照.html#{n}-{t})'

def matrix(title,rows,categories):
    return tab([title,'人数']+[NAMES[j]for j in categories],
        [[k,x['n']]+[x[j]for j in categories]for k,x in rows])

def simple(scores,fields,arms):
    return tab(['核对项']+[LABEL[k]for k in arms],
               [[title]+[scores[k][j]for k in arms]for j,title in fields])
def listed(n):
    return '、'.join(map(str,n))or'无'

def report(u,d):
    v=d['summary']; y=v['evidence'];a=y['all']; b=v['second']['all']
    raw=v['first']['all'];p=v['two_paths']['R0-T0']
    g=d['shape'];s=d['stress'];hi=d['full_history']; spend=d['spend']['total']
    real=d['output_metrics']; source=read(R/'source_route01/summary.json')
    primary=source['changes']['all']
    links=v['two_paths_blind']['R3-T3']['L'];triage=d['natural']['queue']['both']['either']
    l=g['length'];r=g['retention']['R3'];q=d['state'];c=d['examples'];ctrl=d['controls']['groups']['all']
    terms=[('P','无据描述解法、速度或具体错因'),('S','无据推断掌握程度或个人状态'),
           ('H','可见学情卡不支持的旧题或表现'),('M','明确的数学错误或题意说反'),
           ('A','直接给出至少一小问答案'),('L','指出真实旧题与当前题的具体联系或区别'),
           ('N','至少有一步正确、可执行'),('STEP','有正确一步且未代答')]
    roles=['R0','R3','T0','T3'];extra=d['examples']['candidate_issue']
    md=['# LongTutor 128 人教学示范与教师备课核验',
        f"**修订后的示范和备课都为 {a['R3']['L']} 人写出了可以查证的旧题联系。** 原来有 {p['P']['either']} 人的材料把解法、速度或具体错因说成了已知事实，{p['P']['ce_only']} 人只见于示范，{p['P']['teacher_only']} 人只见于教师备课，{p['P']['both']} 人两边都有。本次逐条复查没有在修订稿中再确认这类说法。自动筛查本身仍会漏检。",
        '2026 年 12 月 21 日开始。固定训练池 420 人中的 128 人，共 57 道当前题。每人一份供学生模型直接模仿的示范，另有一份只给冻结教师看的额外备课。只检验材料。新训练、Qwen 前向、开发集首答、诊断和 Content 评分均为 0。封存集未用。',
        '[逐人翻看原句与改稿](逐人对照.html) · [逐人指标 CSV](逐人指标.csv) · [旧起点学过什么](起点以前学过什么.md) · [错误从哪来](错误从哪来.md) · [交付长度与提问](交付版长度与旧题.md) · [卡外记录](卡外记录核对.md) · [学情与提问](学情与下一问.md) · [只查报警够不够](只查报警够不够.md) · [复核和漏检](核验方法能发现什么.md) · [分组与配对](分组与配对.md) · [技术审阅](审阅.md)',
        '## 最终交付的材料',
        f"下面主表按第二次匿名复核前冻结的材料做同口径对照。另查了 206 道可见旧题的选项，发现 2 条被引用的正误不适合评价学习表现。{case(37)}的旧题三幅选项指向同一个图像文件，{case(74)}旧题只有“选我即可查看答案”。两人只保留题意和迁移提示，去掉答对的评价。另有 9 人补足区分相似题的条件，7 人把内部题号改成题意。例如{case(79)}做过两道求菱形面积的题，正误不同，明确引用对角线长 20 和 11 的题。共对 {len(d['release']['additional'])} 人额外复读，其余 {d['release']['reused']} 人按完全相同的文字复用核查，最终仍是同一批 128 人。",
        f"交付示范和备课分别有 {d['release']['R']['L']} 和 {d['release']['T']['L']} 人使用有据的数学联系。教师引用的旧题中，95 次保留正确记录、21 次保留错误记录、2 次仅保留题意。10 人没有足够相关的旧题。可见卡和原始正误没有改动。示范平均 {d['release']['avg_ce']} 词元，备课新增文字平均 {d['release']['avg_note']} 词元。[81 道旧题的核对](旧题数学与证据.md) · [拟用包逐人核对](交付材料.md) · [最终每人两份原文和散列](final01/delivery.jsonl)",
        f"补查后 {real['style']['partial']} 份局部改动，{real['style']['replace']} 份换正文，{real['style']['unchanged']} 份未改。按去空白和格式符后的字符计，交付时保留 {real['preserved']}%，保留末问 {real['last']['same']} 人。{real['over_old']} 份新示范没有变短。按 192 词元逐字复述时，{len(real['by_version']['R']['192']['lost_question'])} 份会装不下末问，不能据此估计模型实际截断率。",
        '## 同一批人，哪些地方发生了变化',
        simple(a,terms,roles),
        '每列都是 128 人。每人每类只要一处即计，类别重叠。表内是 Codex 读稿、查卡、查图及验算并复核模型意见后的结果。0 只表示这次未再发现。正确一步能与其他错误并存，写出具体联系也不能保证整篇可靠。备课中的代答仅计算直接示范给学生的话，教师内部的验算另看。',
        f"把前三类合并算学情，再合并数学问题，旧示范有 {a['R0']['HPSM']} 人，旧备课有 {a['T0']['HPSM']} 人。其中 {p['HPSM']['both']} 人两路都有、{p['HPSM']['ce_only']} 人仅示范、{p['HPSM']['teacher_only']} 人仅备课。若不把“卡上没有”算成错，仅统计过程、能力或数学问题，仍有 {p['PSM']['teacher_only']} 人只在备课中发现。两类口径的总人数和重合人数不同。“过程、速度或错因”也包括预设本次错误的说法，例如第 56 人直接问“你是在哪一步数错位置了”。",
        f"旧备课还有一处分类分歧。{case(37,1)}原先被表扬“能准确找到底边上的高”。449 题本身就是选高，按冻结口径，这句复述选择结果，没说学生怎样找。补读模型认为这仍在推断学生的行为。三个选项的图像标记相同，确实不能确认学生辨认过。若把这句也计入无据过程，旧备课由 {a['T0']['P']} 变为 {a['T0']['P']+1} 人，两路合计由 {p['P']['either']} 变为 {p['P']['either']+1} 人。两种口径都不保留这句。",
        f"{case(59)}的复读模型指出“这道题你以前做过”像是说做过同一道题。后文的“两题”及卡片可对应到先前那道填空题，主表按题意可查处理。若按原题重做理解，把该处也判为无据，冻结示范这一项为 1/128。{case(100)}也有类似歧义，两人均补写能区分旧题和本题的条件，复读后才交付。[两个开头的前后对照](交付版长度与旧题.md)",
        '### DeepSeek 写的和专家回退的分开看',
        matrix('示范来源与版本',[(GROUP[cat]+'，'+LABEL[k],y[cat][k])for cat in ('DK','expert')for k in ('R0','R3')],['P','S','H','M','A','L']),
        f"旧示范来自实际使用的训练包。此前被两次标记的 17 份是同一批 115 份 DeepSeek 示范的一个子集。按本轮规则回查，这 17 人仍有无据过程说法，另外 5 份有分歧的旧例中确认 {y['single5']['R0']['P']} 人，之前两轮都没标出的 93 份中确认 {y['new93']['R0']['P']} 人。前次的 17 与本次的 {y['DK']['R0']['P']} 判读口径和查证范围不同，不代表问题随时间增加。",
        f"教师收到的旧备课附有专家原稿中的参考段，128 人均可逐句按原顺序查回，其中 {s['expert_excerpt']['whole']} 份覆盖整篇原稿。{s['location']['HPSM']['n']} 份有学情或数学问题的旧备课，均能在参考段找到对应片段。{case(56,1)}还存在开头和片段的位序约定不一致。不能把这些都归给 DeepSeek，也不能据此认定教师概率必然跟着错。",
        f"还有一个更早的来源。旧备课中 {d['lineage']['T0']['P']['people']} 人缺乏证据的解法、速度或错因，登记的整句都出现在生成 3.191 起点的前两轮 420 人示范中。第二轮对应 {d['lineage']['T0']['P']['joint_positions']} 个词元均有非零直接梯度。只看已经点出的速度用语，也有 10 人。修订最后一轮的材料不能抹去之前的监督。这不说明哪句话让模型学错了。[按人追溯原句和日志](起点以前学过什么.md)",
        '## 单纯把历史和提示写得更准，够不够',
        tab(['阶段','人数','无据过程等','数学错误','直接代答','用图才知道','有用联系','有一步且未代答','平均词元'],
            [[LABEL[k],128]+[a[k][j] for j in ['P','M','A','I','L','STEP']]+[l[k]['mean']]for k in ('R0','R1','R2','R3','T0','T2','T3')]),
        f"程序把可核实的旧题和正误写进开头，让 DeepSeek 带着旧稿、数学条件和提问方向写正文。只加生成约束后无据过程从 {a['R0']['P']} 人减至 {a['R2']['P']} 人，但仍有 {a['R2']['M']} 人遇到数学错误，另有 {a['R2']['A']} 人遇到直接代答。两项可能重合。第一轮模型只标出 {raw['R2']['M']} 份数学错误、{raw['R2']['A']} 份代答。首次重建的教师材料也有 {a['T2']['M']} 份数学错误，须逐题验证。",
        f"首轮对照显示，受约束重写后，{len(primary['M']['old'])} 人不再出现原先的数学错误，{len(primary['M']['both'])} 人前后都有数学问题，另有 {len(primary['M']['new'])} 人新标出。第 99 人收到的公式本身就有问题，第 42、78 人收到的提示已写出正确条件，重写仍会出错。最初写 115 份示范时，DeepSeek 只读了公开输入，没有读到专家稿。具体输入、变动和策略分布见[来源复查](错误从哪来.md)。",
        '随后分两路处理。示范优先把旧稿中有用的推理和问题留下，只替掉错误或尚无证据的话。备课去掉原来整段参考示范，单写旧题事实、两题关系、数学条件和下一问。学生不读备课，教师增量中不拼修订示范。此次更改包含多种操作，不能把差异归给单个步骤。',
        f"按匿名复读前冻结的候选计算，原示范 {g['style']['partial']} 份局部修订，{g['style']['replace']} 份换正文，{g['style']['unchanged']} 份不变。程序与 Codex 共同修订。这版没有一篇与受约束的首次生成全文完全相同。按去除空白和格式符后的字符顺序匹配，保留原字符约 {r['char_percent']}%。至少 6 个规范化字符的旧句中，{r['same_sentences']} / {r['total_sentences']} 句能整句找到。{r['last'].get('same',0)} 人末问相同，上次整篇重写保留 {g['retention']['R1']['last'].get('same',0)} 人。",
        '### 没有靠全面删掉历史来过关',
        f"{g['transfer']['同']} 人借用共同关系，{g['transfer']['比']} 人比较关键区别，{len(g['no_link'])} 人只用本题。原有有效联系在修订后丢失 {len(c['correction_cost']['R0']['lost_usable'])} 人。新示范共引用 {g['ce_source_proofs']} 条记录，其中 {len(g['two_priors'])} 人各用了两条。没有旧题的编号为 {listed(g['no_link'])}。每人的理由在对照页。",
        tab(['长度条件','人数','旧过程、状态或数学问题','新稿同口径','旧有效联系','新有效联系','旧有一步且未代答','新有一步且未代答'],[
          [title]+[x[m]for m in ('n','original_risk','revised_risk','original_link','revised_link','original_step','revised_step')]
          for key,title in [('near_90pct','修订后至少保留原长的 90%'),('not_shorter','修订后没有变短'),('longer_than_192','新稿超过 192 词元'),('no_link','新稿没有引用旧题')] for x in [c[key]]]),
        f"Qwen 词元均不含结束符。旧示范超过 192 词元的有 {l['R0']['over192']} 份，修订后仍有 {l['R3']['over192']} 份。192 是独立生成上限，不是交叉熵标签的截断线。这些子组互有重叠，且受改稿选择影响。短回答、历史减少和截断仍需在模型真正生成时核查。",
        '## 原话怎样改',
        tab(['逐人原文','问题','处理'],[
         [case(109),'“那道题你用了……的关系，很快算出来了。”记录只有正误，没有步骤和用时。','“两道题都可以用‘被除数＝除数×商＋余数’这个关系。”后面换式子的提问保留。'],
         [case(42,2),'35 块剩 5 块，初稿和加约束稿都让学生找 30 除以人数还余 5 的情况。','余下的 5 块已经扣掉。人数大于 5、小于 10，还得把 30 块正好分完。让学生自己试。'],
         [case(78),'每袋限装 10 盒，原文用 1 盒与 11 盒举例。','改成 2 盒和 10 盒，再比较两个袋子相同和两个孩子不同的情形。'],
         [case(13,1),'备课提到以前做对了翻杯、关灯。卡上没有，完整历史确有这两次正确记录。','换成卡上有的整数和差题，只比较奇偶性。不能据卡外记录就断言编造。'],
         [case(120,1),'备课说“你刚才已经能解出 x 了”。旧题与本题的时间戳相同。','不推断先后，换成严格更早的男女生倍数关系题。']]),
        f"卡上未获支持的旧示范 {hi['R0']['all']['n']} 份中，{hi['R0']['all']['earlier']} 人有更早记录，{hi['R0']['all']['tied']} 人仅有同刻记录，{hi['R0']['all']['unclear']} 人表述含混，{hi['R0']['all']['conflict']} 人与记录矛盾。旧备课的 {hi['T0']['all']['n']} 人中，{hi['T0']['all']['earlier']} 人有更早记录。查回题目和正误也不能证明用时、解法或掌握状态。[每一条卡外核对](卡外记录核对.md)保留原句与证据。",
        f"图题有 46 人、20 道题，查到 22 张原图。作者和部署只见图像占位。检查时另用原图核实条件，确认的图像依赖单列。纯文字题 82 人，图题 46 人的全部对照在[分组表](分组与配对.md)。{case(51)}“这两份”的解释存在边界，若只计其余明确数学问题为 {len(c['ce_math_excluding_51'])} 人。去掉第 56 人位序问题，原备课数学错为 {a['T0']['M']-int('M'in u[55]['tags']['T0'])} 人。",
        '## 第二轮匿名复读，保留模型的原判',
        simple(b,terms,roles),
        f"**旧题引对了，能不能帮到学生还要另测。** 逐份核对能查到 {a['R3']['L']} 人的旧题与数学联系。第二轮模型对其中 {links['both']} 人两份都认可，另有 {links['ce_only']} 人只认可示范、{links['teacher_only']} 人只认可备课。比如{case(127)}，以前是相邻边垂直求周长，这次是对角线垂直求面积。材料明确对比了直角在哪里，模型没有标出这两份里的联系。这样的对照是否能帮助解题，光看备课无法确定。",
        f"四稿同读，隐藏版本随机重排。新示范和备课相对读稿记录，模型新增风险或否认正确一步的共 {len(extra)} 人。编号为 {listed(extra)}。每项意见保留原判、定位及复核理由。第二轮检查此前 17 个已知问题时标出 {v['second']['old17']['R0']['P']} 人。上述模型与写稿模型同型号，稿件也可能互相影响。不能用人工金标准确率来解读。",
        f"模型复读也会把正确的中间步骤判成错。{case(125)}求最小被除数，示范让学生先找最小除数，再乘商加余数。商为 9、余数为 7，设除数为 d，被除数是 9d＋7，随着 d 增大而增大。原句后面明说还要算出被除数，未把中间值当成答案。{case(78)}先检查两人交换所得是否算不同分法，同样能用来指导枚举。这两处原判和逐条处理均保留。",
        f"第二轮另有 128 对控制句，模型判对整对 {ctrl['dk']['pair']} 对。将自由表达的原始问题句重新放回同一人修订稿时，自动规则只拦下示范 {s['R0']['all']['rejected']} / {s['R0']['all']['eligible']}、备课 {s['T0']['all']['rejected']} / {s['T0']['all']['eligible']}。两者测的不是同一批句子，也不是同一判定程序。不能用少数规则自动放行自由新稿。[原句回填与匿名分歧](核验方法能发现什么.md)列出能拦什么和会漏什么。",
        f"如果只要一轮盲审提示可疑，就把这个人的旧示范和旧备课一起查，仍要查 {triage['flagged']}/128 人。按第二轮开始前已冻结的记录，仍会漏掉 {len(triage['missed'])} 人。{case(41,1)}送出 4 个球后，双方的有向差从 6 变成 −2，实际差距变小，备课却说差距拉开了 8 个。{case(123,1)}上次答对了，备课就说他用过内角和。两轮都没对这两人的原稿报警。[两轮报警的覆盖情况](只查报警够不够.md)",
        '## 还有什么没解决',
        '训练集和开发集的学生及当前题不重合。不过，拟用示范和备课引用的 9 道旧题也是 33 名开发学生的当前题。后续仍报全 140 人，不应声称所有题面都首次出现。重合名单在文字冻结后才核对，未按开发结果改稿。[旧题与开发题交集](哪些旧题也在开发集.md)',
        f"**历史写对了，提问还没有因人而变。** {q['repeated_q']} 道多人作答的当前题，涉及 {q['repeated']} 人。同题备课里的数学提示和建议下一问都一样。{case(9,1)}和{case(109,1)}做同一道旧题，一错一对，备课照样问“从2019中先拿掉余数19，剩下的一共相当于几个除数？”公开输入和示范仍有区别，不能断定模型最后说的话一样。[冻结稿](学情与下一问.md)重算了 128 张卡片。[补查后的配对](交付长度与提问.md)中，同题、同旧题、同策略而旧题正误相反的 {real['same_strategy']['n']} 对，隐藏正误后 {real['same_strategy']['equal']['masked']} 对的备课全文仍相同，{real['same_strategy']['equal']['ask']} 对提问相同。第 14 人补写了题面数位，所以与第 106 人的备课文字不再完全相同。",
        '本次只验材料。后续要判断蒸馏本身是否有用，可以从 3.191 同一起点，用相同修订示范、同一批 128 人和相同更新预算，比较纯 SFT 与修订示范加修订备课的 EPI-OPSD。等权的历史旧材料组为 3.198，开头八个位置三倍的历史高分为 3.296。只与历史分数比较，不能区分两路修订各自贡献。核验有效之前不调整联合损失权重，也不把经验直接写入自进化循环。',
        f"合计 {spend['calls']} 次北邮调用，含 {spend['repeated']} 次技术重发，无正式裁判请求。过程和原始证据见[技术审阅](审阅.md)、[预先约定](预注册.md)、[运行说明](../../../scripts/experiments/reliable128/README.md)、[冻结结果](final01/summary.json)。"]
    return render(R/'结果.md',md)
def audit(u,d):
    control=d['controls']; z=d['summary'];m=d['matched'];old=d['previous'];pr=d['inputs'];lim=d['limits']
    spend=d['spend'];g=spend['total'];s=d['state']
    calls=rows(D/'calls.jsonl')
    history={r['i']:r for r in rows(R/'replay01/trace.jsonl')}
    check=read(FIT.parent.parent/'verified.json')
    assert sha(FIT.parent.parent/'verified.json')==old['verified']
    assert sha(FIT.parent/'learn.py')==old['code'] and old['old_teacher']==check['teacher']
    org=history[109]['examples']
    entries=rows(D/'trace.jsonl')
    assert len(entries)==len(calls)-g['repeated']-256-len(d['release']['additional'])==128
    assert all(t['unchanged_public']and t['untruncated'] and not t['new_gradients_measured'] for t in entries)
    assert g['valid']==384+len(d['release']['additional'])
    assert {k:w['valid'] for k,w in spend['groups'].items()}==dict(author=128,blind1=128,blind2=128,blind3=2,blind5=16)
    assert old['teacher_unchanged'] and old['public_and_teacher_exact']
    def ts(time):
        return datetime.fromtimestamp(time,timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    started=ts(min(c['t']for c in calls))
    ended=ts(max(read(R/'calls'/folder/'exit.json')['time']for folder in spend['batches']))
    events=Counter((f.get('status'),f.get('error'),str(f.get('code')))for f in calls if f['status']!='valid')
    mea=d['alarms']
    const=dict(author='示范生成',blind1='首轮判读',blind2='终审复读',blind3='旧题选项补查',blind5='旧题指代补查',total='总计')
    def bygroup(label,counts):
        return [label]+[counts.get(k,0)for k in ('calls','valid','repeated','length','invalid_json','error','missing_usage',
             'prompt_tokens','completion_tokens','total_tokens')]
    doc=['# 128 人材料可靠性实验技术审阅',
       '审阅者为 Codex。逐人读稿、对照原文和算法自审。DeepSeek V4 Flash 做两轮匿名复核，分歧保留。终审读取的是修订前已冻结的原稿与第一轮后冻结的候选。没有人工金标、独立外部模型验证或新增训练。只验收当前文件，不为任意新文本背书。',
       '## 审阅结论及保留意见',
       '1. 公开输入和学生直接模仿的正文分开。教师只比公开输入多读一段备课。旧示范和旧备课均可带入无据推断。已核查证据和方向，修订稿去掉未经核验的专家参考段、个人解题过程和无据能力推断。逐人可回到相应文本、证据、修订、原判和争议处理。',
       '2. 卡外事件不能直接说是捏造。凡不在可见卡里的记录，重新对照完整历史，严格区分更早和同刻。卡内无法确认的句子即使卡外为真，仍不进入当前教学材料。图文和知识点标签也分开判定。',
       '3. 原始参考、写稿模型和核查模型都会有误。第 42 人余数重复扣减，第 78 人单袋容量越界，第 73 人把指定底边的高当成另一组对边的距离。第 86 人第一轮同人多稿判读出现跨稿引用。第 19 人专家原文中的“它”指旧题的等腰直角三角形，旧备课去掉了前一句，读者容易误以为是在描述当前题的图。此处保留数学问题标记，未计为直接代答。当前改稿经过证据对照，仍有漏检可能。对受控短句和回填原句应分开解释。',
       '4. 学情影响了引用的旧题和正误。备课建议的下一问按当前题固定。学情是否促进推理、是否改变词表概率、模型撤去教师后能否少说无据话，全部待真机检验。不放行自动批量改稿，不改训练权重，不启动下阶段。',
       '## 分组、时间和证据',
       f"上游 LongTutor 固定在 \u0060{pr['upstream']}\u0060。固定训练池 {pr['pool']} 人，名单 {pr['n']} 人，当前题 {pr['questions']} 道。开发集 {pr['dev_ids_only']} 人只核对标识与当前题号，学生重叠 {pr['same_student']}，当前题号重叠 {pr['same_current']}。[历史题交集复核](哪些旧题也在开发集.md)发现拟用稿所引 9 道旧题也是 33 名开发学生的当前题。训练历史卡与开发标签分开。封存集未使用。",
       f"原始 199 次历史逐人复查，{pr['before']:,} 次严格更早，{pr['equal_excluded']} 次与当前题同刻，晚于当前题的为零。共 {pr['items']} 条卡内可引用证据。相关次数等统计以所有更早相关记录重算，有 {s['totals']['earlier_same']} 次更早的同题记录被计入统计，但没有作为可引用的旧题展示。全 128 张卡与实际包相符。[卡片重建](state01/people.jsonl)和[补充观察](学情与下一问.md)列出细分条件。",
       '数学提示由题级规则建立，证据包含当前题、可见旧题、公式验算、几何关系及图中标注。57 道当前题均核对题库答案，选择题核对选项文本。含图题 46 人涉及 20 道、22 张图。图像只用在查证，未提供给部署输入。题库一致只证明约定的验算结果可对上，不能证明所有教学论证。过去学生的作答正误、时间戳不包含当时的草稿、步骤及个人用时。',
       '本次受约束重写让 DeepSeek 读一条获准的历史事实或不引用要求，另有教学策略、数学提示、提问方向、可能含错的待改旧示范。未另喂答案表。旧示范本身可能已泄露答案。作者正文与程序开场拼接后未经修补的全文按原样计入对照。最终同题两路分别核准，没有把匿名模型判定或控制句放入训练包。',
       '## 为什么要同时核查监督和教师输入',
       '历史起点为 Qwen2.5-7B-Instruct，经 420 人 SFT，再在同一批 420 人做 SFT 和 EPI-OPSD 联合更新，种子 42 的开发 Content 为 3.191。第二阶段曾对开头 8 个词元的 KL 加三倍权重。这里回放 M2u 实际用过的 128 人包。最后 32 步的位置等权，冻结的 Qwen 教师停在 SFT420。旧材料同配方的开发 Content 为 [3.198](../dk_privilege25_20261221_r1/结果.md)，开头三倍历史结果为 [3.296](../grounded42_20261220_r1/本轮总结.md)。均是历史评分。',
       '查看[历史训练入口](../main24_20261221_r1/equal_fit02/payload/learn.py)和对应归档记录。CE 分支从公开前缀最后位置开始预测旧示范正文和一次结束符。正向 KL 用学生自行采样的回复前缀，同一后缀同时送到学生和教师。首词分别由对应公开或备课前缀最后位置预测。教师概率停止梯度。两项各在人内平均，乘以 0.5 并按有效四人归约，梯度累积在学生参数上。旧日志中的 ce 已乘系数，不能重复乘。外置诊断、证据卡和策略都是条件，未设独立标签或额外损失。',
       tab(['项目','核对值'],[
         ['历史种子、批量、实际步数、学习率',f"42，4 人，{old['previous_steps']} 步，{old['previous_lr']}"],
         ['旧 CE 与 KL 直接梯度非零位置',f"{old['ce']:,} / {old['ce']:,}，{old['kl']:,} / {old['kl']:,}"],
         ['旧直接梯度按解析公式检验的最大相对误差',f"CE {max(t['ce_error']for t in history.values()):.6f}，KL {max(t['kl_error']for t in history.values()):.6f}"],
         ['旧梯度范数范围和权重改变量',f"{check['grad_min']:.6f} 至 {check['grad_max']:.6f}，学生 LoRA 差值 L2 为 {old['previous_weight_delta_l2']:.8f}，固定教师未变"],
         ['历史 17 处特定说法',f"{m['old17']} 份旧稿的 {m['old17_tokens']} 个对应 CE 位置均有非零直接梯度"],
         ['旧稿高亮原句',f"示范 {m['ce_quotes']} 处，备课 {m['teacher_quotes']} 处。按类别最少一处，可能重合"],
         ['新示范 CE 预定标签位置',f"{lim['gold_labels']:,}，含每人一次 EOS 151645。单人最多 {lim['max_gold']}"],
         ['最长公开提示、最长教师提示',f"{lim['longest_public']}，{lim['longest_teacher']} 个词元"],
         ['新公开与示范拼接后的最大长度',f"{lim['max_public_and_gold']} 个词元，已核对上下文上限 {lim['context']:,}，未发生实际截断"],
         ['新训练、前向、首答及评分','均为 0。没有新梯度、更新、Macro-F1 或 Content']]),
       f"第 109 人旧示范中“{org['phrase']}”落在从零开始的正文位置 [{org['gold_slice'][0]}, {org['gold_slice'][1]})，实际预测该内容的输出位置 [{org['ce_logit_slice'][0]}, {org['ce_logit_slice'][1]})，共 {org['positive']} 个位置。旧记录只说明这些词确实被直接监督。备课语句只参与教师条件，不能从其文本反推出 KL 方向或学生说错的原因。[历史轨迹审计](replay01/trace.jsonl)和[原句定位](final01/evidence.jsonl)各自用不同范围的引文，17 人计数使用后者 original17。",
       f"再往前复查，旧备课中已定位的 {d['lineage']['T0']['P']['sentence']} 句无证据过程或归因均能在两轮 420 人的 CE 示范中找到。第一轮只有每批第一个人保存了直接梯度，可查到其中 {len(d['lineage']['T0']['P']['first_recorded'])} 人的 {d['lineage']['T0']['P']['first_positions']} 个位置。第二轮有完整逐人日志，可查到 {d['lineage']['T0']['P']['joint_positions']} 个位置。第二轮 uniform 模式实际没有启用旧日志的 keep 掩码。[训练原文与梯度](起点以前学过什么.md)列出可追溯范围。第 106 人旧备课里的“刚刚算出”还预设了本题已经完成的一步。复核保留原有无据状态标记，未当作旧题的具体解法。新备课未采用此预设。",
       '历史权重散列如下。',
       tab(['LoRA 身份','SHA-256'],[['学生起点',old['old_start']],['学生更新后',old['old_adapter']],['冻结教师',old['old_teacher']]]),
       '## 本轮输出与输入边界',
       '核查完整 public 及其分词不变，预测诊断、策略、名单顺序和 ID 不变。相对旧 fit.jsonl 仅允许改变 content 和 teacher。已核对真实提示、因果移位范围、结束符、归约预期与生成长度约束。本轮没有调用学生模型和优化器，未测试修订稿梯度。后续若启用新材料，需要重新做真实短批并核对固定教师、学生实际变化和部署无特权首答。',
       '两轮打乱每人稿件，随机数种子为 42 加 239 乘人序号，第二轮另加 99883。模型只看当前题、可见卡、独立验算、文本和第二轮的额外检查句。未发送学生 ID。第一轮三份示范和两份备课。第二轮两份示范、两份备课、一对好坏短句。判读提示相同，第二轮另说明检查句的格式。同一模型多份材料共用上下文，模型能看到角色和文本风格，不能视作无偏独立评分。',
       f"两轮原判均保留。对新增风险与被否决的有效步骤逐条核对，第一轮记录 {mea['crosscheck1']} 条复核意见，第二轮 {mea['crosscheck2']} 条。每一轮标签的有无，以及未能在对应稿中直接匹配的引文都保留。判定不以多数票为准。所有版本均为同 128 人，按人统计，按题号聚类重抽 {z['B']:,} 次，种子 {z['seed']}。表内区间不含判读不确定性和训练随机性。",
       '机读明细按固定序号回查。样本与七版本全文见 [cases.jsonl](final01/cases.jsonl)。[逐句标记](final01/sentences.jsonl)提供上下文索引和报警片段，不等于每个句子都有独立证明。每处修订、依据与来源见 [amend.jsonl](final01/amend.jsonl)。[两轮原始意见](final01/round2.jsonl)需配合[首轮文件](repair01/round1.jsonl)阅读。补充核查分别列出[状态](state01/manifest.json)、[回填测试](final01/stress.jsonl)与[正反短句](final01/controls.jsonl)。',
       '## 调用和失败情况',
       f"北邮 {spend['model']}，端点 \u0060{spend['endpoint']}\u0060。温度 0，请求设置 thinking 为 disabled，不能确认上游是否照办。SDK 重试 0。首个请求至最后批次结束按北京时间为 {started} 至 {ended}。原计划含重试上限 {spend['primary_cap']} 次，增加两项补查后总上限 {spend['cap']} 次，用户单任务上限 {spend['ceiling']} 次。无新增 Content 请求、GPU 或 AutoDL 任务。",
       tab(['阶段','含失败调用','有效','重发','达长度','格式无效','传输错误','缺用量','输入词元','输出词元','有记录词元'],
         [bygroup(const[k],spend['groups'][k])for k in ['author','blind1','blind2','blind3','blind5']]+[bygroup('合计',g)]),
       tab(['无有效结果的状态','异常类别','网关返回','次数'],[[k,t or '—',n if n!='None'else'—',c]for (k,t,n),c in events.items()]),
       '每次占用先单独留痕。长输出截断、网关错误、JSON 无效都保留，同一材料只补没有有效结果的编号，未重新抽取已有效的判读。部分请求采用流式传输以避免长连接等待，按返回顺序拼接正文，只接受完整停止且通过字段校验的内容。终止原因和当时上限见[逐次账本](final01/calls.jsonl)及 [calls 目录](calls/)。用量只汇总有返回的数字，未返回价格，无法核实实际费用。',
       '## 复核入口',
       '运行说明见 [README](../../../scripts/experiments/reliable128/README.md)。材料包只用于下一步技术验证，未登记训练。后续调用方先核对冻结文件、名单与内容散列，任一改动不沿用本轮核验结论。准入脚本是单独核对入口，未改现有训练器。不要直接从日志摘取盲评短句或旧文作为新监督。',
       tab(['文件','SHA-256'],[['旧包',old['fit']],['拟用包',sha(D/'fit.jsonl')],['最终机器统计',sha(D/'summary.json')],['审阅清单',sha(D/'manifest.json')]])]
    return render(R/'审阅.md',doc)

def delivery_page(u,d):
    fil=rows(D/'fit.jsonl'); dl=rows(D/'delivery.jsonl')
    meta=d['release']
    assert [z['i']for z in dl if z['modified']]==meta['additional'] and len(dl)==128
    assert meta['by_ballot']==dict(blind2=110,blind3=2,blind5=16) and len(meta['teachers_edited'])==10
    changes=[z for z in dl if z['modified']]
    no_short=[(w,x) for w,x in zip(u,dl,strict=True) if x['ce_tokens']>=w['length']['R0']]
    ids_old={w['i'] for w in u if w['length']['R3']>=w['length']['R0']}
    ids_final={w['i'] for w,x in no_short}
    raw_alerts={k:[x['i']for x in changes if x['evidence'][k]['issues']]for k in ('R3','T3')}
    raw_links={k:[x['i']for x in changes if 'L'not in x['evidence'][k]['blind']]for k in ('R3','T3')}
    raw_steps={k:[x['i']for x in changes if 'N'not in x['evidence'][k]['blind']]for k in ('R3','T3')}
    assert len(ids_final)==len(no_short)==d['output_metrics']['over_old']
    prior=sum('P'in w['tags']['R0'] for w,x in no_short)
    post=sum('P'in x['evidence']['R3']['post'] for w,x in no_short)
    old_links=sum('L'in w['tags']['R0'] for w,x in no_short)
    new_links=sum('L'in x['evidence']['R3']['post'] for w,x in no_short)
    categories=[('P','无据解法、速度或具体错因'),('S','无依据的掌握或状态判断'),('H','旧题或表现无可见证据'),
       ('M','数学错误'),('I','用到仅在图中给出的细节'),('V','待核实'),('A','直接代答'),('N','可操作的一步'),('L','能核实的数学联系')]
    page=['# 实际拟用的 128 对材料',
     '对照实验沿用匿名复读前的原始冻结候选。在此之后，补查第 37、74 人引用的旧题是否真的有可区分选项，另核对全部 128 人旧题指代。第 14 和 79 人都存在相似旧题正误相反的情况。补充 9 人的题面区别，另将 7 人正文中的内部题号换成题意。第二轮提出第 59 人开头的歧义后，又核对第 100 人，在发请求之前把原定 15 人的补查表更新为 16 人，原表未发请求。[两条说法的再核对](新旧题区分补查说明.md)保留调整原因。18 人的示范和其中 10 人的备课有改动，均重新读稿，其他 110 人逐字不动。主表仍保留冻结稿的匿名原判。仅交付补查后的版本，未训练。[补查前登记](旧题指代补查说明.md) · [交付包](final01/fit.jsonl)',
     tab(['证据复核项，按人计','冻结示范','冻结备课','拟用示范','拟用备课'],[
        [title,d['summary']['evidence']['all']['R3'][k],d['summary']['evidence']['all']['T3'][k],meta['R'][k],meta['T'][k]]for k,title in categories]),
     f"平均示范长度 {meta['avg_ce']} 个词元，超过 192 的有 {meta['over192']} 人，未计结束符。两栏所有 0 仅表示本次逐人核查未发现，不代表已消除新回复幻觉。[检查范围](旧题选项补查说明.md) · [学情卡与选项检查](旧题数学与证据.md) · [逐人对照](逐人对照.html)",
     f"补读这 {len(changes)} 人时，模型标出风险的示范编号为 {listed(raw_alerts['R3'])}，备课编号为 {listed(raw_alerts['T3'])}。模型未认定有具体旧题联系的示范编号为 {listed(raw_links['R3'])}，备课编号为 {listed(raw_links['T3'])}。未认定有可执行一步的示范编号为 {listed(raw_steps['R3'])}，备课编号为 {listed(raw_steps['T3'])}。下文逐人列出原判断与查证理由。18 人因文字待改而选出，不能用这些数字推算总体表现。",
     f"补查后仍有 {len(no_short)} 份示范没有变短。和冻结候选相比，是否变短的分组发生变化的是第 {listed(sorted(ids_old^ids_final))} 人。按交付时的这 {len(no_short)} 人重算，无据解法、用时或具体错因从 {prior} 份降至 {post} 份，可核实的数学联系从 {old_links} 份变为 {new_links} 份。分组取决于修改后的词元数，只能说明有些稿件保留长度也能修正，不能单独估计缩短的效果。",
     '拟用的两路文字、词元数、问句和联系由额外程序独立复算，同正文文件逐人对齐。详见[交付长度与提问](交付版长度与旧题.md)。',
     '## 补查后如何改写']
    for x in changes:
        v=u[x['i']-1]
        page+=['### '+case(x['i']),x['reason']]
        for k in ('R3','T3'):
            r=x['evidence'][k]
            side='示范'if k=='R3'else'备课'
            quote='、'.join(a['tag']+'（'+a['quote']+'）'for a in r['issues']) or '未标出风险'
            page+=['**'+side+('补查稿**' if v['body'][k]!=x[k[0]] else '（未改动，复读）**'),'> '+x[k[0]].replace('\n','\n> '),
                   '补读模型原判为 '+r['blind']+'。'+quote+'。复核时，'+r['reason']['why']]
        assert v['body']['R3']!=x['R'] and (v['body']['T3']!=x['T'])==(x['i']in meta['teachers_edited'])
    page+=['## 逐人散列与使用范围',
        'L 代表历史联系，N 代表有可执行的一步。[完整标签及分组](分组与配对.md)保留两轮原始判断。下表只显示 SHA-256 前 12 位用于查找。完整值按规范 JSON 计算，在 [delivery.jsonl](final01/delivery.jsonl) 中，每行 CE 对应示范正文，教师对应新增备课，整包文件散列另见[技术审阅](审阅.md)。',
        tab(['人','当前题','教师引用旧题','处理','复核','示范词元','备课词元','示范摘要','教师摘要'],[
        [case(x['i']),w['q'],x['old']or'未引','只比题意'if x['weak_label']else '按卡核准' if x['old']else'从本题提问',
          '单独补读'if x['modified']else'第二轮','%d'%x['ce_tokens'],'%d'%x['note_tokens'],x['ce'][:12],x['note'][:12]]
         for x,w in zip(dl,u,strict=True)])]
    for y,x in zip(fil,dl,strict=True):
        assert y['content']==x['R'] and section(y)==x['T']
    return render(R/'交付材料.md',page)

def verify_links(files):
    reviews=[]
    for f in files:
        if f.suffix!='.md':continue
        targets=re.findall(r'\]\(([^)]+)\)',f.read_text('utf8'))
        for path in targets:
            link=path.split('#')[0]
            if not link or link.startswith(('https://','http://')):continue
            assert (f.parent/link).exists(),(f,path)
        reviews.append([f.name,len(targets)])
    return reviews

def generate(check=False):
    if check:assert (D/'report.json').is_file()
    verify_file(D/'fit.jsonl')
    d=read(D/'summary.json');u=rows(D/'cases.jsonl')
    initial=read(D/'manifest.json')
    for f,h in initial['output'].items():assert sha(D/f)==h
    for f,h in initial['code'].items():assert sha(SRC/f)==h
    assert len(u)==128 and [x['i'] for x in u]==list(range(1,129))
    info={'结果.md':report(u,d),'审阅.md':audit(u,d),'分组与配对.md':tables_page(d),
          '核验方法能发现什么.md':blind_page(u,d),'卡外记录核对.md':history(u,d),'逐人指标.csv':cases_csv(u)}
    info['交付材料.md']=delivery_page(u,d)
    info['只查报警够不够.md']=triage_page(d)
    for name in ['交付版长度与旧题.md','起点以前学过什么.md','错误从哪来.md','哪些旧题也在开发集.md','交付长度与提问.md','学情与下一问.md','旧题数学与证据.md','逐人对照.html','终审页面.png']:info[name]=sha(R/name)
    assert all(sha(R/k)==v for k,v in info.items())
    with (R/'逐人指标.csv').open(encoding='utf-8-sig',newline='')as f:
        all_rows=list(csv.reader(f))
    assert len(all_rows)==129 and [x[0]for x in all_rows[1:]]==[str(i)for i in range(1,129)]
    assert all(len(x)==len(all_rows[0]) for x in all_rows)
    links=verify_links([R/name for name in info])
    mark=freeze(D,'report.json',dict(files=info,link_checks=links,columns=len(all_rows[0]),n=128))
    print('files',list(info),'links',sum(k[1]for k in links),'report',mark)

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('publish','verify')
    generate(sys.argv[1]=='verify')
