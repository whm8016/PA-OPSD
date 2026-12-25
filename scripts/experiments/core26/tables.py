"""Build plain-language, audit-linked tables from final immutable local receipts, no model calls."""
from . import *
from .plan import SPECS,verify
from ..main24.baseline import METRICS
from .rating import TYPES
from collections import Counter
import sys,math

names={'raw':'裸 7B','b0':'B0  420 SFT','b1':'B1  示范','b2':'B2  示范＋OPSD',
 'b3':'B3  首错','b4':'B4  首错＋OPSD','b5':'B5  示范＋反馈 OPSD','b6':'B6  首错＋反馈 OPSD'}
paired_names={'b6-b2':'同时加入首错监督和教师反馈','b6-b3':'首错监督加带反馈的 OPSD，CE 权重减半','b6-b4':'首错监督不变，教师加反馈',
 'b5-b2':'完整示范不变，教师加反馈','b4-b2':'同样备课，改变 CE 目标','b3-b1':'只做 CE，改变监督目标','b2-b1':'示范加 OPSD，CE 权重减半',
 'b6-b0':'新组合相对续训起点','b0-raw':'420 人监督微调相对裸模型','b6-b5':'同样带反馈，改变 CE 目标',
 'b1-b0':'示范相对起点','b2-b0':'示范与 OPSD 相对起点','b3-b0':'首错相对起点',
 'b4-b0':'首错与 OPSD 相对起点','b5-b0':'带反馈的示范组相对起点','b6-b1':'新组合相对完整示范'}
def row(*a):
    assert all('|' not in str(x) and '\n' not in str(x) for x in a)
    return '|'+'|'.join(map(str,a))+'|'
def tab(t,title):
    z=title.split()
    t.extend(['',row(*z),row('---',*(['---:']*(len(z)-1)))])
def fmt(x,decimals=3):
    return '待补' if x is None else f'{x:.{decimals}f}'
def pct(x):
    return '无分母' if x is None else f'{100*x:.1f}%'
def sign(x,d=3):
    if x is None:return '待补'
    return f'{x:+.{d}f}'.replace('-','−') if abs(x)>1.e-10 else f'{0:.{d}f}'
def cell(v,ratio=True):
    if v is None:return '缺评'
    factor,d=(100,1) if ratio else (1,3)
    return f"{sign(v['delta']*factor,d)} [{sign(v['low']*factor,d)}, {sign(v['high']*factor,d)}]"
def save(dest,name,items):
    with (dest/name).open('x',encoding='utf8',newline='\n') as f:
        f.write('\n'.join(items)+'\n')
def path(tag,fn='verified.json'):
    return R/tag/fn
def receipt(tag):
    return read(path(tag))
def result(tag,fn='summary.json'):
    return read(path(tag,fn))

def training(tag):
    plan=verify()
    dest=R/tag;dest.mkdir()
    ht=receipt('full_check01');a=receipt('receipt01');qr=receipt('weights_full01')
    assert a['check']==qr['proof']==sha(path('full_check01'))
    assert a['weights']==sha(path('weights_full01'))
    assert ht['matched']==128 and ht['mode']=='full' and ht['active']==29
    assert all(sha(path('receipt01',k))==h for k,h in a['files'].items())
    t=['# 八组训练和读出的实测数据','',
       '2026 年 12 月 21 日。固定 128 人，来自 420 人训练池。每个续训组从同一 SFT420 快照开始，只训练一轮。每批 4 人，共 32 步。学生模型为 Qwen2.5-7B-Instruct。冻结同源教师。学习率 0.00005，裁剪 1，权重衰减 0，训练时关闭 Dropout，种子 42。部署评测各 140 人。','',
       '首错组有 29 人只监督旧稿被替换的一段，另 99 人各自使用已核验的完整示范。B5、B6 的教师仅对这 29 人追加核实理由和事实。OPSD 联合组的交叉熵与正向 KL 权重各半。只有 CE 的组权重为 1。','',
       '## 实际收到监督的位置','',
       'CE 旧前缀用作上下文，其直接梯度为零。局部纠正不补结束符。完整示范含结束符。KL 来自学生在这次更新前自己写的回复，覆盖已采样的所有位置，包括实际采到的停止词元。']
    tech={x['arm']:x for x in rows(path('full_check01','tech.jsonl'))}
    tab(t,'组 人数 真实步数 首错人数 反馈人数 CE位置 旧前缀遮罩 CE结束符 KL位置 KL停止符 采样触顶')
    for k in list(SPECS)[2:]:
        g=a['groups'][k];m=g['measured'];z=tech[k]
        assert m['ce_active']==z['ce_tokens'] and m['kl']==z['kl_tokens']
        t.append(row(names[k],z['fit'],z['steps'],m['corrections'],m['feedback'],m['ce_active'],m['ce_masked'],m['ce_eos'],m['kl'],m['kl_eos'],z['rollout_truncated']))
    t.extend(['','## 梯度、权重与复载','',
        '逐人核对 logits 上的直接梯度。CE 比对掩码后的 softmax 减目标独热向量，KL 比对学生概率减固定教师概率，均乘实际损失权重再按有效位置和每批四人归约。梯度误差列为相对误差最大值。权重变化独立读取保存后的 392 个 LoRA 张量，按缩放后的 BA 矩阵相对同一起点计算 Frobenius 范数。'])
    tab(t,'组 CE误差 KL误差 零梯度CE位置¹ 零梯度KL位置 梯度范数最小 梯度范数最大 更新模块 有效权重变化 峰值GiB')
    for k in list(SPECS)[2:]:
        g=a['groups'][k];m=g['measured'];z=tech[k];b=qr['delta'][k]
        assert z['reloaded'] and z['teacher_unchanged'] and z['mindelta']>0 and b['minimum']>0
        t.append(row(names[k],pct(g['ce_error']),pct(g['kl_error']) if m['kl'] else '—',m['ce_zeros'],m['kl_zeros'] if m['kl'] else '—',fmt(g['gradient_min']),fmt(g['gradient_max']),b['modules'],fmt(b['frobenius'],5),fmt(z['max_memory_gb'],2)))
    t.extend(['','¹ 零梯度统计只包括应受直接监督的目标位置，不计旧稿遮罩。训练时将每个 Dropout 模块的概率设为零，保存的适配器配置保留起始配置 0.05。学生更新覆盖 28 层各七个投影模块。所有组的有效更新与保存结果核对通过，教师参数保持一致。','',
       f"四个在线组在第三批首次遇到可纠正的学生。前 12 人采样逐词一致，第 11、12 人同一前缀下已有教师条件之别。128 人中共 {len(a['same_online'])} 人的四份在线稿完全相同，其余人的比较允许此前更新导致的轨迹差异。",'',
       '## 部署时的无特权首答','',
       '每一位学习者在八组中的提示词元相同，收到题面、学情卡、外置预测诊断及指定策略。贪心解码上限 320 词元。训练采样上限 192 词元。设备时间含加载、核查、该组更新及生成，未计入网络排队和回传。'])
    tab(t,'组 开发人数 平均词元 超过192 触及上限 空答 设备用时秒')
    for k in SPECS:
        g=a['groups'][k]
        t.append(row(names[k],g['n'],fmt(g['length'],1),g['past192'],g['truncated'],g['empty'],fmt(g['seconds'],1)))
    dg=ht['diagnosis']
    t.extend(['','## 诊断单项离线复核','',f"预测诊断是所有组共用的输入。正确 {dg['correct']}/140，Macro-F1 为 {dg['macro']:.4f}，未解析 {dg['empty']} 人。没有训练诊断头，没有诊断金标 CE 或诊断教师 KL，裁判调用 0 次。下表行是真实诊断，列是预测。"])
    labels=['概念缺口','过程错误','回忆失败','迁移不足']
    tab(t,'真实类别 人数 召回率 F1 '+' '.join(labels)+' 未解析')
    for i,label in enumerate(dg['labels'][:4]):
        item=dg['classes'][label]
        t.append(row(labels[i],item['n'],pct(item['recall']),fmt(item['f1']),*dg['matrix'][i]))
    t.extend(['','[逐题配对](../full_check01/pairs.jsonl) · [每组验收](../full_check01/tech.jsonl) · [直接监督与权重记录](../receipt01/verified.json) · [CPU 核验](../weights_full01/verified.json) · [短批](../short_check01/verified.json) · [128 人名单与设计](../plan.json)'])
    save(dest,'训练与诊断.md',t)
    dump(dest/'verified.json',dict(api=0,program=sha(__file__),tables=sha(dest/'训练与诊断.md'),inputs={k:sha(path(k)) for k in ('full_check01','receipt01','weights_full01')}))

def outcomes(tag,gname):
    plan=verify()
    dest=R/tag;dest.mkdir()
    checks=['ratings01','exposure01','opportunity01','changes01','figure_rates01','view01',gname]
    grade=receipt(gname);rt=receipt('ratings01')
    assert all(sha(path(gname,k))==v for k,v in grade['files'].items())
    assert rt['summary']==sha(path('ratings01','summary.json'))
    budget=read(R/'content_budget.json')
    assert grade['inputs']==budget['dry'] and receipt('view01')['grade']==sha(path(gname))
    assert receipt('changes01')['stats']==receipt('opportunity01')['ratings']==sha(path('ratings01'))
    assert receipt('figure_rates01')['primary']==rt['verdicts'] and receipt('view01')['summary']==rt['summary']
    g=result(gname);scores=result(gname,'contrasts.json')
    ts=result('ratings01');oc=result('opportunity01');pics=result('figure_rates01');changes=result('changes01')
    trajectories=receipt('exposure01')['stats']
    order=list(SPECS)
    bl=read(path('blind01','binding.json'))
    note=''
    if 'revision' in plan:
        lx=receipt('labels01')
        assert lx['matched']+lx['new']==lx['unique']==bl['unique']
        note=f"本轮按人和可见原文复用 {lx['matched']} 份同一判读者的旧记录，另读 {lx['new']} 份。"
    t=['# 首答逐项结果与配对比较','',
       f"2026 年 12 月 21 日。八组各 140 人，共 1,120 份首答。同一学生完全相同的文字合并一次，隐藏组名后判读 {bl['unique']} 份文本，再按原始索引还原。{note}判读者为 Codex。没有双人独立复核。同一开发集多次使用，以下为探索性结果。",'',
       '所有组都使用同一套无特权提示和外置诊断。LongTutor 正文评分为四个维度和裁判另给的总体分，均为 1 至 5 分。项目沿用四项均分做教学对照。评分没有单独的数学正确项。其余均为项目补充核查。表中除分数、比率、词元数及区间外均为人数。','',
       '[逐题首答](../view01/首答对照.html) · [口径](../判读约定.md) · [源题补核](../原题补核约定.md) · [题目重合](../audit02/dev_overlap.jsonl) · [盲读原文](../blind01/masked.jsonl) · [原始读数](../ratings01/verdicts.jsonl)','',
       '## 旧反馈有没有命中当次草稿','',
       '以下只看训练，按同一问题的同一断言核对。四个在线组均有 128 份当次采样，29 人有旧稿纠正，其余 99 人没有可比的旧稿批注。每人的当稿采样早于这一条反馈参与更新。批注针对过去的错误，不能把当稿的不同说法算成单次纠正成功。']
    tab(t,'组 旧稿可核 同错 明确核对 未涉及 待判 采样触顶 历史同错 数学同错 图示同错')
    for k in ['b2','b4','b5','b6']:
        h=trajectories[k]
        assert sum(h['all'].values())==29
        t.append(row(names[k],'29/128',*[h['all'].get(c,0) for c in 'SRNU'],h['truncated'],*[str(h['by_kind'][c].get('S',0))+'/'+str(n) for c,n in zip('HME',[22,6,1])]))
    t.extend(['','[核对约定](../旧稿与当稿核对约定.md) · [逐条判断](../exposure01/verdicts.jsonl) · [隐藏组名的草稿](../exposure01/masked.jsonl)'])
    for scope in ['all','strict']:
        d=ts[scope]['tally']
        n=d['b0']['n'];u=d['b0']['text'];j=d['b0']['image'];pop=d['b0']['items']
        if scope=='strict':
            t.extend(['','## 严格子集','',
                 '排除曾做过当前题、训练侧当前题面重合、当前题或题面在 420 人对照所查历史中出现的情况。这些条件可能重叠。严格子集检验对已识别重合的敏感性，不能排除预训练见过题目。'])
        else:t.extend(['','## 全开发集'])
        t.extend(['',f"共 {n} 人、{pop} 道不同当前题。无图片占位的 {u} 人涉及 {d['b0']['text_items']} 道题，附图 {j} 人单列。",'',
           '### 文字题上的错误、教学引导和覆盖','',
           '明确错、正确一步、泛答、待判互斥。代答另计。有效推进指至少有一个正确、可执行的步骤，整段无明确数学错且未给最终答案。可判率的分子为明确错与正确一步之和。最后一列要求同时没有历史失实或无据能力判断。'])
        tab(t,'组 明确错 正确一步 泛答 待判 代答 有效推进 可判率 可判中出错 有效且史实可靠')
        for k in order:
            a=d[k]
            t.append(row(names[k],a['M'],a['P'],a['W'],a['U'],a['D'],a['step'],pct(a['coverage']/u),pct(a['conditional_error']),a['strict_step']))
            assert a['M']==sum(a['math_type'].values())
        tab(t,'错误类型 关系 计算 条件 操作 结果')
        for k in order:t.append(row(names[k],*[d[k]['math_type'].get(typ,0) for typ in TYPES.values()]))
        t.extend(['','### 历史与引用','',
            f'下表均看全部 {n} 人。历史失实按编造过程、正误颠倒和内容失实三类取并集。能力断言单列。可信联系要求说清有记录支持的数学联系且没有上述四种问题。旧题号只计方括号等显式编号，排除当前题。卡外包含完整历史可查、同刻和更早未查到，三者可重叠。'])
        tab(t,'组 历史失实 编造过程 正误颠倒 内容失实 能力断言 可信联系 旧题号 卡外 同刻 前史未见 平均词元')
        for k in order:
            a=d[k]
            t.append(row(names[k],*[a[f] for f in ('wrong_facts','H','O','K','B','grounded','cites','outside','ties','missing')],fmt(a['length'],1)))
        target=oc['b0'][scope]['opportunity']
        t.extend(['','单看题干与可见旧题时，'+str(target['n'])+' 人能列出一个可借用的例子。下表按此名单观察模型是否讲出可信的数学联系。可以用其他有据的关系。一次访问不能证明模型看懂了整个学习过程。'])
        tab(t,'组 可信联系 错过或无据 失实 有效且有联系¹ 其他人中有联系')
        for k in order:
            b=oc[k][scope];q=b['opportunity'];w=b['others']
            assert q['n']+w['n']==n and q['grounded']+w['grounded']==d[k]['grounded']
            t.append(row(names[k],f"{q['grounded']}/{q['n']}",len(q['lost']),q['wrong_facts'],f"{q['cautious_step_link']}/{q['text']}",f"{w['grounded']}/{w['n']}"))
        t.extend(['','¹ 同时满足正确、未代答和有据联系。这一列只看有可借用旧题的文字题。输入机会由同一判读者在看本轮隐藏组名的回复前标记。[140 份旧题关系](../links02/examples.jsonl)','',
            '### LongTutor Content 子任务','',
            '使用固定上游评分器和北邮 deepseek-v4-flash。四项均分为项目预先指定的教学读数，另列官方字段 overall_score。这里用未舍入分值做配对，表格显示三位小数。只对评满的组列分。'])
        if budget.get('secondary_deferred'):
            t.extend(['','本批优先补齐两个基线与 B2、B3、B4、B6 的缺分。B1、B5 只保留可复用和同批重复的结果。列中“待补”表示没有完整分数，不用于比较。“未命中”是需要新评分的位置数，含本轮未请求的位置。'])
        tab(t,'组 已评分 历史利用 策略匹配 连贯性 易懂度 四项均分 裁判总体分 缓存 本批重复 未命中')
        for k in order:
            w=g[k][scope]
            assert w['n']==n and sum(w['source'].values())==n
            t.append(row(names[k],f"{w['ok']}/{n}",*[fmt(w['dimensions'].get(m)) for m in METRICS],fmt(w['mean4']),fmt(w['dimensions'].get('overall_score')),*[w['source'].get(f,0) for f in ['archive','repeat','new']]))
        t.extend(['','### 同人配对变化及 95% 区间','',
            '左组减右组，数学、历史与题号按百分点，教学按 1 至 5 分的原分差。按当前题号整组配对有放回抽样 20,000 次，固定种子 42。区间描述这一批题目的波动，不包括更换训练种子或判读者的波动。前三行是重点比较。'])
        tab(t,'比较 明确错↓ 有效推进↑ 历史失实↓ 可信联系↑ 四项均分↑ 裁判总体分↑')
        for pair,b in ts[scope]['pairs'].items():
            comp=scores[scope].get(pair,{}).get('mean4')
            t.append(row(pair.upper(),*[cell(b[k]) for k in ('M','step','wrong_facts','grounded')],cell(comp,False),cell(scores[scope].get(pair,{}).get('overall_score'),False)))
        tab(t,'比较 变量 错转有效 有效转错 新增数学错 去掉数学错 题号变化 纠正但减分 新错但加分')
        for pair,b in ts[scope]['pairs'].items():
            e=changes[scope][pair]
            ntr=lambda m:e['math'].get(m,{}).get('n',0)
            t.append(row(pair.upper(),paired_names[pair],ntr('error>step'),ntr('step>error'),b['M']['plus'],b['M']['minus'],
                 cell(b['cites']),len(e['math_improved_score_down']) if e['full'] else '缺评',len(e['math_worse_score_up']) if e['full'] else '缺评'))
        t.extend(['','两项变化的交互为 (B6−B4)−(B5−B2)。它衡量教师反馈在两种监督下的作用是否不同。一个区间跨零时，样本不足以确定该项差异方向。'])
        tab(t,'交互 明确错 有效推进 历史失实 可信联系 旧题号')
        t.append(row('百分点',*[cell(ts[scope]['interaction'][k]) for k in ('M','step','wrong_facts','grounded','cites')]))
        t.extend(['','### 原图补核','',
           '第一列为无图占位和虽附图却可从文字求解的人。附图题含文字足够、需看图、选项图片重复三种。模型没有收到图像，若断言只有看图才知道的细节，另记一次无据图示。有效且有据一列从数学有效推进中排除无据图示，未再检查历史。使用源题库辅助的结果另列，不替代主表。'])
        image=pics[scope]
        tab(t,'组 文字足够时错 附图文字可解错 需看图错 重复占位错 附图合计错 无据图示 全部明确错 全部可判 全部有效 有效且有据')
        for k in order:
            def ratio(what,field='M'):
                b=image[what]['tally'][k];return f"{b[field]}/{b['n']}" if b['n'] else '—'
            z=image['inclusive']['tally'][k]
            assert z['n']==n and z['M']==d[k]['M']+image['image']['tally'][k]['M']
            t.append(row(names[k],*[ratio(p) for p in ('text_sufficient','text_illustrated','visual_needed','repeated','image')],ratio('image','unseen'),*[z[f] for f in ['M','coverage','step','visible_step']]))
    t.extend(['','[全组分差分解](../changes01/summary.json) · [配对区间与人数](../ratings01/summary.json) · [图题补核原话](../figure_rates01/decisions.jsonl) · [全体数学区间](../figure_rates01/summary.json) · [全部 Content 分](../'+gname+'/summary.json) · [Content 配对区间](../'+gname+'/contrasts.json)'])
    save(dest,'全部结果表.md',t)
    dump(dest/'verified.json',dict(api=0,program=sha(__file__),tables=sha(dest/'全部结果表.md'),inputs={k:sha(path(k)) for k in checks}))
if __name__=='__main__':{'training':training,'outcomes':outcomes}[sys.argv[1]](*sys.argv[2:])
