"""Tables for the frozen evidence. All person-level counts retain the fixed 128 unless a subgroup is named."""
from . import *
from .browse import archive
from .count import has,subset
import csv,io

LABEL={'R0':'旧示范','R1':'上次整篇改写','R2':'只加约束生成','R3':'逐份修订示范','T0':'旧备课','T2':'按证据重编备课','T3':'复核后的备课'}
NAMES={'H':'记录错配','P':'无据过程、错因或速度','S':'无据能力或状态','HPS':'卡内无据学情','PS':'过程或状态','M':'数学错误','HPSM':'学情或数学','PSM':'过程、状态或数学','V':'待核实','I':'仅原图支持','A':'代答','L':'有效联系','N':'正确一步','STEP':'有一步且未代答','SAFE_LINK':'联系、引导均在且无风险'}
GROUP={'all':'固定 128 人','DK':'旧稿来自 DeepSeek','expert':'旧稿为专家回退','text':'当前题纯文字','picture':'当前题含图','old17':'此前两次均标出过程问题','single5':'此前仅一次标出过程问题','rest111':'其余 111 人，含回退稿','rest98':'DeepSeek 稿除去已知 17 人','new93':'DeepSeek 稿此前两轮均未判为过程问题'}
READ={'evidence':'对照原始记录与数学条件后的判读','first':'第一轮匿名判读，未经过修正','second':'第二轮匿名判读，未经过修正','codex_before':'本地首读，修订稿为终审前版本','after_first':'第一轮原文核实后、第二轮开始前'}
STATUS={'earlier':'更早有相符记录','tied':'仅同刻','conflict':'原始记录相反','unclear':'仍不确定'}
def tab(head,rows):
    def cells(r):
        return '|'+'|'.join(str(v).replace('|','｜').replace('\n',' ') for v in r)+'|'
    l=[cells(head),cells(['---']*len(head))]
    for values in rows:
        assert len(values)==len(head)
        l.append(cells(values))
    return '\n'.join(l)
def render(path,body):
    return archive(path,'\n\n'.join(body).strip()+'\n')

def csv_file(p,headers,values):
    stream=io.StringIO(newline='')
    writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(headers)
    for r in values:
        assert len(r)==len(headers)
        writer.writerow(r)
    return archive(p,'\ufeff'+stream.getvalue())

def history(rows,stats):
    h=stats['full_history']
    spans=[]
    for row in rows:
        brief=row['backcheck']
        for k,u in brief['findings'].items():
            proof='、'.join(v['question']+('对' if v['status']=='正确' else '错') for v in u['evidence'])
            quote=' / '.join(z['quote'] for z in row['samples'][k] if z['tag']=='H')
            spans.append([row['i'],LABEL[k],quote,STATUS[u['status']],proof,u['why']])
    a=['# 学情卡没有写，能断定是凭空编的吗？',
       '不能。卡上看不到某道题，完整的旧记录里可能有。这一页只补查“是否做过哪些题、答对还是答错”。即便答对，也没有当时的推导、错因和用时。当前课程材料仍只写卡内且发生在本题之前的事实。',
       f"固定 {h['n']} 人，每人 199 条。共 {h['full']:,} 条，严格早于当前题的 {h['early']:,} 条，同刻的 {h['ties']} 条。模型学情卡合计可引用 {h['visible']} 条。同一题多次作答按各次记录的时间和正误核查，不能用去重后的题号替代作答次数。",
       '## 卡内无法支撑的记录类说法',
       tab(['材料','原稿来源','当前卡不能支持']+list(STATUS.values()),
           [[LABEL[k],{'all':'全组','DK':'DeepSeek','expert':'专家回退'}[g],x['n']]+[x.get(s,0) for s in STATUS] for k in ('R0','T0') for g,x in h[k].items()]),
       '来源列按学生直接模仿的旧示范划分。旧备课里的参考段均来自旧专家稿。此处按每人每份材料分类，只查 H 类说法中的历史事件。匹配更早记录不等同于原句的每个修饰词都有证据。不同版本、同一人不能相加。',
       '## 旧示范直接写出题号的卡外引用',
       '只数正文中用方括号明写且不等于本题的题号，同一人同一编号只算一次。备课尾部的候选清单不算在内。隐式描述另见下一张表。',
       tab(['人','抽取自','题号','判定','早于当前次数','同刻次数'],[[r['i'],LABEL[r['k']],r['q'],STATUS.get(r['category'],r['category']),r['early'],r['tie']] for r in h['explicit']['outside']]),
       '## 每份原材料与对应记录',
       tab(['人','版本','原话片段','查回结果','涉及题号','如何解释'],spans),
       '每人的时间、证据原文和散列见 [history.jsonl](final01/history.jsonl)。这一步在初读后追加，未向写稿人、判读模型或学生补发卡外记录。[对照页](逐人对照.html)']
    return render(R/'卡外记录核对.md',a)

def tables_page(d):
    z=d['summary']
    base=['# 配对统计与匿名判读原数',
          '每人每项至少出现一次就记 1。以当前题是否含图分组，两类学生材料和教师材料分别计数。多数题对应多人。单项可重叠。所有判断都是对训练材料的核验，未生成新学生模型的开发首答。详见[口径](预注册.md)与[题图说明](图题与复核补充.md)。',
          'L 为有据且能说明数学关系或区别的旧题联系。N 为至少一步正确可执行。即使其他句子有错误，L 或 N 仍可为真。“有一步且未代答”要求 N 且未标 A。“均通过”还要求没有标出任何 H、P、S、M、A、V 或 I。每组的备课也按同一批示范来源划分。',
          '两轮都隐去版本，逐人随机排序。第一轮有三份示范、两份备课。第二轮有两份示范、两份备课和一对检查句。缺数据的版本未拼入同一轮。原始判读、初读和复核结果分别记录，发生分歧就回到记录、题意与原句。']
    metrics=['H','P','S','HPS','M','V','I','A','L','N','STEP']
    for name,heading in READ.items():
        base+=['## '+heading]
        groups=GROUP if name in ('evidence','first','second') else {'all':GROUP['all']}
        for g,v in groups.items():
            a=z[name][g]
            base+=['### '+v,tab(['材料','人数','当前题数']+[NAMES[k] for k in metrics]+['均通过'],
                [[LABEL[k],x['n'],x['q']]+[x[m] for m in metrics]+[x['full']] for k,x in a.items()])]
    for key,label in [('paired','证据核对'),('blind_paired','第二轮匿名初判')]:
        base+=['## '+label+'的配对结果',
             '人数取同一批 128 人。变化为后者减前者的百分点。将同一当前题的学生作为一组，按 57 题有放回抽样 20,000 次，种子 42。区间为重抽分布的 2.5% 与 97.5% 分位数，不含人评差异、改稿选择或训练随机性。对有益项，后出现算增加。']
        for pair,m in z[key].items():
            a,b=pair.split('-')
            base+=['### '+LABEL[a]+' → '+LABEL[b],
            tab(['项目','前','后','前有后无','前无后有','两次有','两次无','变化（百分点）','95% 区间'],
              [[NAMES[k],v['before'],v['after'],len(v['before_only']),len(v['after_only']),v['both'],v['neither'],f"{v['change_pp']:+.1f}",f"{v['low']:+.1f} 至 {v['high']:+.1f}"]for k,v in m.items()if k in NAMES])]
    base+=['## 两轮原稿判读的一致性','同一模型，材料组合和顺序不同。一致可能来自共同漏检，不是对人工金标的正确率。',
        tab(['原稿','项目','初核有','终审有','两次有','至少一次有','有无一致 / 128'],
        [[LABEL[k],NAMES[j],z['first'],z['second'],z['both'],z['either'],z['same']]for k,table in z['agreement'].items()for j,z in table.items()if j in ['P','S','HPS','M','A','L','N']])]
    return render(R/'分组与配对.md',base)
def cases_csv(records):
    metrics=['H','P','S','M','V','I','A','L','N']
    headings=['编号','当前题号','原示范来源','含原图','策略','此前旧问题','修订方式','引用旧题','教师用题号','数学联系','为何没用旧题']
    for k in LABEL:headings+=['%s_%s'%(LABEL[k],NAMES[m])for m in metrics]+[LABEL[k]+'_词元']
    headings+=['原有末问','冻结候选末问','保留原句数','原句数','保留字符数','原字符数','改稿意见','修订复核','完整历史_示范','完整历史_备课']
    headings+=['示范再改','备课再改','补查理由','交付示范改法','教师旧题使用','交付示范词元','交付备课词元','交付末问','交付保留句数','末问超192']
    released=rows(R/'package_check02/inputs.jsonl')
    how={'replace':'换正文','unchanged':'未改','partial':'局部修订'}
    out=[]
    for x in records:
        a=x['reserved_from_old']['R3']
        y=[x['i'],x['q'],'DeepSeek' if x['source']=='DK' else '专家回退',int(x['picture']),x['strategy'],
          ('两次'if x['prior']=='AA'else'一次'if x['prior']in ('AB','BA','AO')else '未标' if x['prior']else '不适用'),
          {'replace':'换正文','unchanged':'未改','partial':'局部修订'}[x['method']],
          '、'.join(x['cited']),x['proposed'] or '',{'同':'共同关系','比':'关键区别','空':'当前题'}[x['transfer']],x['skip'] or '']
        for k in LABEL:y+=[has(x['tags'][k],m) for m in metrics]+[x['length'][k]]
        y+=[a['old_last'],a['new_last'],a['same_sentences'],a['total_sentences'],a['keep'],a['length_old'],x['edits'],x['notes'][3]]
        y+=[STATUS.get(x['backcheck']['findings'].get(k,{}).get('status'),'') for k in ('R0','T0')]
        z=released[x['i']-1];c=z['sizes']['R'];assert z['i']==x['i']
        y+=[int(z['ce_changed']),int(z['note_changed']),x.get('release',{}).get('reason',''),how[z['method']],z['status']or'未引用',
             c['n'],z['teacher_len'],c['last'],z['retention']['same_sentences'],int(c['limits']['192']['lost_question'])]
        out.append([("'"+v if isinstance(v,str) and v.lstrip().startswith(('+','-','=','@')) else v)for v in y])
    return csv_file(R/'逐人指标.csv',headings,out)

def blind_page(records,d):
    a=d['alarms']
    z=d['summary'];c=d['controls']['groups'];s=d['stress']
    by=[['全组','all'],['按题号留出的子组','heldout'],['其余题','remainder']]+[[k,k]for k in ('正误','过程','等式','上限')]
    r=['# 同样的材料，两次匿名判读会漏掉什么',
       '这是模型辅助排查。每人一个对话，隐藏版本、重排文稿。第一轮读五份，第二轮读四份，并加入一对正反短句。两轮都使用北邮 DeepSeek V4 Flash。两轮输入组合不同，又是同一模型，不能当作独立的人工作证。',
       '## 已知 17 人与此前的 5 份分歧',
       tab(['谁标出无据过程','两次都标 / 17','一次标 / 5','其余 DeepSeek / 93','其余全组 / 111','全部 / 128'],
           [[name]+[z[k][g]['R0']['P'] for g in ('old17','single5','new93','rest111','all')]for k,name in [('first','匿名初核'),('second','匿名复读'),('evidence','查对原文后')]]),
       '这些是 R0 中是否出现至少一句无据解法、用时或错因。历史 17 人的旧标签只作回查名单。最终查对使用了旧例和线索，不能据此声称方法独立检出全部已知例。',
       tab(['示范编号','原文','第一轮有过程报警','第二轮有过程报警','原话涉及非零梯度位置数'],
            [[t['i'],t['samples']['original17']['quote'],*['有' if 'P' in v['R0']['blind']else'无'for v in t['reviews']],t['samples']['original17']['positive']] for t in records if t['prior']=='AA']),
       '## 两轮引文能否在对应文稿中直接找到',
       tab(['轮次','引文','逐字定位','未逐字定位','只在同批别稿命中'],[[n,x.get('all',0),x.get('exact',0),x.get('unlocated',0),x.get('other_text_only',0)]for n,x in [('第一轮',a['first']),('第二轮',a['second'])]]),
       '逐字匹配不忽略标点或空白，不能直接匹配也可能仅为标点差异。相反，别稿命中需检查是否串稿。第 86 人首轮把原示范里的 2282 记在原备课上。原备课有其他问题，这一项仍需撤销。两轮每段判读都能在[逐人对照](逐人对照.html)查看。原始标注完整保留，不手改模型输出。',
       '## 正反短句测试',
       '检出指判定错误，未限定错误类别。整对正确还要求对应的正确句没有误报。类别也对再要求错句类别正确。按当前题号散列留出的子组与其他题不重叠，但句型同源。四种情况各 32 对，部分数值重复。程序按已知句型验算，这项成绩只证明受控输入的行为。',
       tab(['条件','句对','题数','模型检出错句','误拒正确句','模型整对正确','类别也对','程序整对且类别对'],
         [[n,v['n'],v['q'],v['dk']['detected'],v['dk']['false_positive'],v['dk']['pair'],v['dk']['exact_pair'],v['code']['exact_pair']]for n,key in by for v in [c[key]]]),
       '## 同人直接改一句时的程序行为',
       tab(['检查项','达到预期','适用人数'],[[{'CE_advice':'示范加当下建议仍通过','T_advice':'备课加当下建议仍通过','CE_equivalent':'等义改写正误仍通过','CE_old17':'原 17 句塞回示范被拦','T_old17':'原 17 句塞回备课被拦','CE_status':'示范翻转正误被拦','T_status':'备课翻转正误被拦','CE_method':'示范虚构过去先圈条件被拦','T_method':'备课虚构过去先圈条件被拦','CE_unsupported':'没引用旧题却插入经历被拦','T_unsupported':'未选旧题却添加虚假编号被拦','T_missing':'教师题号不存在被拦'}[k],v['pass'],v['n']]for k,v in d['controls']['mutations'].items()]),
       f"对先前的 17 个原片段，第一版规则命中 {d['preexisting_regex']} 条，补写规则后命中 {d['new_regex']} 条。调过规则的这 17 条不能当外部检验。构造短句与回填文本不进训练。",
       '## 更换为真实原稿中的问题语句',
       '这项在第一轮读稿快结束时追加。每人、每个来源最多取一个已有问题，按过程、能力、数学排序。过程与能力保留句子，数学保留必要的原文段。把问题句放回同一人的对应候选稿，另加一条安全建议检查是否一律拒收。未找到对应旧问题的人仍在第一列。语句来自同一批原稿，不按受控模板重写。结果只衡量自动规则。',
       tab(['位置与子组','总人数','可回填','规则拒绝','规则放过','正常建议未误拒'],[
           [LABEL[k]+'，'+title,v['n'],v['eligible'],v['rejected'],v['eligible']-v['rejected'],v['good_accepted']] for k in ('R0','T0')
           for name,title in [('all','全部'),('old17','旧17人'),('rest111','其余111人')]for v in [s[k][name]]]),
       '以第 62 人为例，旧 17 人名单收录的是“因为没考虑整体位置而错了”。放回这句能被识别。取同一人另一句“能根据已知连线逐步推出未知部分”，规则就漏了。相同人员不等于相同原句。',
       '**不能把规则通过当成可投训。** 对当前版本逐条查证后只准使用与复核文件完全相同的材料。新生成、改写、换题或换人需要新的核查。逐条见 [stress.jsonl](final01/stress.jsonl) 和 [controls.jsonl](final01/controls.jsonl)。',
       '## 终审新报问题及核对意见']
    xs=[[x['i'],LABEL[k],g['additional_review'],g['reason']['why']] for x in records for k,g in x['reviews'][1].items()if k in ('R3','T3') and g['additional_review']]
    r.append(tab(['人','材料','复读新增疑点','对照原题和证据的意见'],xs) if xs else '本次模型没有对修订稿新增风险标记，也没有否认正确的下一步。模型对是否构成有效联系仍可能与逐条核查不同。')
    r.append('代码表见[执行说明](../../../scripts/experiments/reliable128/README.md)。完整审阅还包括原稿报警、未报疑点和有用联系，不依赖两轮投票决定。')
    return render(R/'核验方法能发现什么.md',r)
