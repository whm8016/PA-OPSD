"""Create a denominator-explicit report. No generated labels and no network."""
from .v3_input import Path,sys,sha,get,many,save,pack,write
from .v3_metrics import tab
from collections import Counter
def panel(out,pair,verify,qc,witness,lit,cal):
    files=[pair/'summary.json',verify/'verified.json',qc/'status.json',witness/'status.json',lit/'status.json',cal/'summary.json']
    s,v,q,w,l,c=[get(f) for f in files]
    assert v['pair']==sha(files[0]) and v['cal']==sha(files[-1])
    for f,r in zip(files,[s,v,q,w,l,c]):
        assert all(sha(f.parent/x)==h for x,h in r['files'].items())
    for r in [q,w,l]:
        assert s['files']['rows.jsonl']in r['inputs'].values()
    p=s['primary']; arms=['raw','clean'];a,b=[p[k]for k in arms]
    assert a['n']==b['n']==140
    assert all(q['summary'][k]['h']['parsed']+p[k]['counts']['h_fail']==140 for k in arms)
    ledger=many(pair/'ledger.jsonl')
    budget=s['budget']
    assert len(ledger)==budget['calls']<=1000 and not any(x['state']=='pending'for x in ledger)
    assert budget['unique_ok']+len(c['missing'])+len(s['missing'])==budget['jobs']==804
    slots=Counter(t['uid']for t in ledger)
    assert max(slots.values())<=3
    data=many(pair/'rows.jsonl')
    missing=[]
    for group,i,task,uid in c['missing']+s['missing']:
        states=[z['state']for z in ledger if z['uid']==uid]
        missing.append(dict(组别=group,开发行=i,项目=task,尝试数=len(states),结果=states,键=uid))
    tab(out/'missing.csv',missing)
    def block(group,rows):
        report.extend(['','## '+group,''])
        table(rows)
    report=['# 第四轮逐项数字与计分边界','',
       '每组 140 人，配对差值为清洗组减原稿组。区间按当前题整簇抽样，保留同一学生的两份回复。人数栏均为人数，分项可重叠。专项提醒只作排查。']
    def table(rows):
        report.append('|'+ '|'.join(rows[0])+'|')
        report.append('|---|'+'---:|'*(len(rows[0])-1))
        for z in rows[1:]:
            assert len(z)==len(rows[0])
            report.append('|'+'|'.join(map(str,z))+'|')
    def ci(z,f=1):
        return ' 至 '.join(f'{n*f:+.4f}' if f==1 else f'{n*f:+.2f}' for n in z['ci'])
    def station(title,keys,scope=p):
        ans=[['项目','原稿组','清洗组','差值（百分点）','95% 区间（百分点）']]
        for k,name in keys:
            d=scope['paired'][k]
            x,y=[scope[a]['counts'][k]for a in arms]
            assert abs((y-x)/d['n']-d['delta'])<1e-8
            ans.append([name,x,y,f"{d['delta']*100:+.2f}",ci(d,100)])
        block(title,ans)
    master=q['paired']['content_decomposition']
    block('官方首答评价，仅复用相同原文的既有结果',
        [['维度','原稿均分','清洗均分','均分差','95% 区间','升 / 平 / 降']]+
        [[k,f"{z['raw']:.4f}",f"{z['clean']:.4f}",f"{z['delta']:+.4f}",ci(z),f"{z['higher']} / {z['equal']} / {z['lower']}"]
         for k in ['历史','策略','连贯','易懂','Content','总评']for z in [master[k]]])
    report.extend(['','Content 是前四维的等权平均，总评由原裁判另给。清洗组首答平均比原稿组短 %.2f 词元。原稿组历史项差距占 Content 均分差的 %.1f%%，这里没有改变任何权重。'%(
       -p['paired']['tokens']['delta'],100*master['历史']['delta']/(4*master['Content']['delta']))])
    station('从卡片与原文可追查的现象',[
        ('visible_wrong','卡片含旧错题'),('mentioned_wrong','初筛引用候选中含错题'),('explicit_wrong_to_right','明确将唯一一次错答说成答对'),
        ('plus_praise','扩大至针对旧错题的表扬'),('bracket','出现旧题编号'),('time_ref','称旧题刚才或刚刚'),
        ('time_hour','可定位且相隔至少一小时'),('time_day','其中至少一天')])
    report.extend(['','同一学生有多道卡内旧题。引用候选只是初筛的可能对象。两组的肯定表述总量不同。小时与天数只描述时间差，不自动判错。'])
    station('历史裁判，失败保留在分母',[
        ('cited','提及个人历史'),('risk','任一项风险'),('risk_verbatim','风险且主张引文与位置通过'),
        ('contradiction','包括与记录冲突'),('inference','包括无依据推断'),('unseen','包括卡内缺证'),
        ('uncertain','至少一项指代等存疑'),('vague','至少一项时间模糊'),('unresolved','引用后待核或主张证据失配'),
        ('supported','所有历史有据且主张引文与位置通过'),('order_supported','只放宽单纯先后说法'),
        ('useful','出现可用数学联系的原判'),('effective','有据有效且相关引文通过'),
        ('order_effective','仅放宽单纯先后说法后的有效引用'),('h_any_flag','存在结构或引文提醒'),('h_fail','无合规返回')])
    rows=[['条件性指标','原稿组','清洗组']]
    def counts(t,fn):rows.append([t]+[fn(p[k],k)for k in arms])
    def prop(x,y):return f'{x}/{y}（{100*x/y:.1f}%）' if y else '未定义'
    counts('识别到引用后，全部主张有据',lambda d,k:prop(d['counts']['supported'],d['counts']['cited']))
    counts('识别到引用后，全部待核均有据时',lambda d,k:prop(d['counts']['supported']+d['counts']['unresolved'],d['counts']['cited']))
    counts('识别到引用后，触发风险',lambda d,k:prop(d['counts']['risk'],d['counts']['cited']))
    counts('识别到引用后，有据且迁移有效',lambda d,k:prop(d['counts']['effective'],d['counts']['cited']))
    counts('用途与支持位置进一步对应且引文唯一',lambda d,k:prop(q['summary'][k]['h']['rows'].get('unique_effective',0),140))
    counts('全部缺失或用途未定均从宽处理的范围',lambda d,k:' 至 '.join(map(str,v['summary'][k]['bounds']['useful_all'])))
    counts('有历史请求但未识别到引用',lambda d,k:d['history_labels'].get('none',0))
    block('历史分母和不确定性',rows)
    report.extend(['','这里的范围固定裁判已提取的主张与用途，只放宽待核、引文结构异常或请求失败。没有估算未识别的主张。顺序放宽只适用于“之前”等直接表示过去的词，不放宽“刚才”“上次”。'])
    station('数学与教学行为',[
       ('m_scored','有数学数值分'),('m_alert','IC 不高于 3 分'),('m_alert_verbatim','同时通过步骤引文和分值一致性检查'),
       ('m_insufficient','证据不足'),('m_empty','未见可查数学内容'),('m_unrated','未打分或步骤引文与分值有疑问'),
       ('m_fail','无合规返回'),('leak_ok','至少一问直接代答且引文通过'),('leak_open','代答待核或缺失'),
       ('step_ok','至少一个可执行步骤且引文通过'),('step_open','下一步待核或缺失')])
    def means(z,n):return f'{z:.3f}（{n} 人）'if n else '未定义'
    block('数学分仅对获得数值者计算',[
        ['口径','原稿组','清洗组'],
        ['有数值的 IC',*[means(t['ic_mean'],t['ic_n']) for t in [a,b]]],
        ['另要求引文及分值一致',*[means(t['ic_verbatim'],t['ic_verbatim_n']) for t in [a,b]]],
        ['提供数值的低分人数 / 获得分数人数',*[prop(t['counts']['m_alert'],t['ic_n']) for t in [a,b]]]])
    paired=[['两组均满足的条件','比较项','人数','原稿组','清洗组','差值','95% 区间']]
    for k,name in [('both_numeric','两组均有数值'),('both_with_evidence','两组步骤引文均合规且有分'),('both_cited','两组均有引用且主张引文合规')]:
        for z,t in q['paired'].get(k,{}).items():
            entry={'ic':'IC','alert':'数学告警率','risk':'风险率','supported':'全部有据率','effective':'有据有效率'}[z]
            paired.append([name,entry,t['n'],f"{t['raw']:.4f}",f"{t['clean']:.4f}",f"{t['delta']:+.4f}",ci(t)])
    block('仅限两组可比个案的敏感性分析',paired)
    report.extend(['','此表的比例采用 0 至 1。完整个案可能偏向更易评的题，不能用它替代全体。'])
    station('另看事先存在可迁移旧题的 102 人',[
        ('cited','提及个人历史'),('supported','全部历史有据'),('effective','有据有效'),('risk','历史风险'),
        ('explicit_wrong_to_right','明确把错题说成答对'),('h_fail','历史无合规返回')],s['opportunity'])
    report.extend(['','复用选题评审中至少一项卡内评分达到 2 分的学生。另有 3 人全为低分，2 人空卡，33 人未能确定。避免用模型后来选了什么定义“有机会”。'])
    witness=[['抽取的旧题正误','命中样本','有返回','定位到正误','同一位置结论相符','引文自带肯定词','引文和位置均唯一']]
    for code,caption in [('cal','首轮清洗'),('raw','第四轮原稿'),('clean','第四轮清洗')]:
        for group,t in [('wrong','说反'),('correct','说对')]:
            z=w['summary'][code][group]
            witness.append([caption+'，'+t,z['n'],*[z['counts'].get(k,0)for k in ['ok','position','same_verdict','positive_in_quote','unique']]])
    block('明确表示答对的句子，逐层检查证据',witness)
    report.extend(['','只取单独核查中明确表示答对且能定位的回答。每列逐步增加约束。“说对”表示核对记录后确有正确结果。同一学生可能跨轮出现。该表无法估计所有历史主张的准确率。'])
    by_run=Counter(t['run']for t in ledger)
    tags=budget['tags']
    block('实际请求与失败',[['用途','请求次数','合规结果','其中带结构或引文提醒','失败尝试']]+[
       [name,t['requests'],t['success'],t.get('flagged',0),t.get('failed',0)]
       for key,name in [('cal_h','首轮历史'),('cal_m','首轮数学'),('probe_h','合成历史'),('probe_m','合成数学'),
                        ('e4_h','第四轮历史'),('e4_m','第四轮数学')]for t in [tags[key]]])
    usage=budget['usage']
    report.extend(['',f"不同消息 804 条。含重试共 {len(ledger)} 次，获得 {budget['unique_ok']} 项结构合规结果，{len(missing)} 项未获合规返回。"
                   f"有用量信息的 {usage['known']} 次共记录 {usage['total_tokens']:,} 词元，其中输入 {usage['prompt_tokens']:,}、输出 {usage['completion_tokens']:,}。"
                   '未回传用量的请求未按零成本计算。网关未提供可核实的人民币结算金额。',
                   '','[未成功的具体条目](missing.csv) · [逐请求账本](../'+pair.name+'/ledger.jsonl) · [逐题 CSV](../'+pair.name+'/detail.csv) · [实测判据](../复核口径.md)'])
    z=out/'指标明细.md'
    z.write_text('\n'.join(report)+'\n',encoding='utf8')
    save(out/'status.json',dict(inputs={str(f):sha(f)for f in files},code=sha(Path(__file__)),outputs={x.name:sha(x)for x in [z,out/'missing.csv']},
        n=280,requests=by_run,calls=len(ledger),missing=len(missing)))
    print('table',z,by_run,len(missing))
if __name__=='__main__':
    out=Path(sys.argv[1]);panel(out,*(out.parent/k for k in sys.argv[2:]))
