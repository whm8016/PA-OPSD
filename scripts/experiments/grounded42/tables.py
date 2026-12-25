"""Emit complete study and verification tables from checked artifacts only. No new calls."""
from .attest import LABELS
from . import R,SRC,TEACHER,START,read,sha,dump
from .compare import PAIRS
from ..dk_joint42.analysis import NAMES
import sys

def num(v):
    return '未评' if v is None else f'{v:.3f}'.replace('-','−')
def diff(v,m=1):
    return '未评' if v is None else (f'{v*m:+.1f}' if m==100 else f'{v:+.4f}').replace('-','−')
def ci(p,m=1):
    if not p.get('ci'):return '未估'
    return ' 至 '.join(diff(x,m) for x in p['ci'])
def combine(x,m=1):return diff(x.get('mean'),m)+'（'+ci(x,m)+'）'
def wins(x):return ' / '.join(str(x.get(k,'—')) for k in ('win','tie','loss'))
def table(header,values):
    def line(v):
        assert len(v)==len(header) and not any('|' in str(z) or '\n'in str(z) for z in v)
        return '|'+('|'.join(map(str,v)))+'|'
    return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1)),*map(line,values)])
def saved(p,pars):
    text='\n\n'.join(pars)+'\n'
    if not p.exists():p.write_text(text,'utf8')
    assert p.read_text('utf8')==text
    return sha(p)
def overview(f):
    stats=read(f/'stats.json')
    q=read(f/'context/proof.json')
    t=read(f/'phrases/stats.json')
    assert sha(f/'stats.json')==q['source']==t['source']
    groups=stats['groups'];d=stats['stats']
    p=['# 各组首答、证据核查和成对差值',
       '每行均为同一批 140 人、92 道题。首答时只用公开输入，诊断和教学策略沿用固定预测。Content 为官方历史、策略、连贯、理解四项的均分。总体是独立一项。均分按原脚本处理成功评分，另列有效数和失败范围。未评保留所有首答和离线复核。',
       table(['学生模型','有效 / 140','Content','历史','策略','连贯','理解','总体','平均词元','达到 192','空稿'],
         [[LABELS[k],v.get('ok','未评'),*[num(v.get('mean',{}).get(c)) for c in NAMES],round(v['tokens'],1),v['cap'],v['empty']] for k,v in d.items()]),
       '## 逐人对照',
       '前项减后项。表内区间均按当前题号聚类，种子 42，配对重抽 20,000 次，取第 2.5 和 97.5 百分位。胜、平、负按前项的四维均分相对后项逐人统计。单次训练和一次读稿的不确定性没有包含在内。反复查看开发集和多组比较也会放大偶然差异。']
    def caption(k):return ' 减 '.join(LABELS[c] for c in k.split('-'))
    p.append(table(['两组','配对成功','差值与 95% 区间','胜 / 平 / 负','题号等权','失败取极值范围'],
       [[caption(k),v['compared'],combine(v),wins(v),num(x.get('question_balanced')),' 至 '.join(map(num,v['all_bounds']))]
        for k,x in stats['pairs'].items() for v in [x['mean4']]]))
    if stats['interaction']:
        p.append('修订稿上加入 OPSD 的差值，再减旧稿上加入 OPSD 的差值为 '+combine(stats['interaction']['mean4'])+'。这是比较两次替换一半 CE 后的变化，不能把总增益都算给蒸馏。')
    p+=['## 真实记录与教学内容',
        '按同一读稿约定重新看各组，140 人都查历史。无据过程包括解法、速度、错因。正误说反指与所引旧题冲突，旧题内容错误包括虚设具体旧题。三类并集每人只计一次。能力或记忆断言另列。具体联系须能指向题目中的数量关系或操作。可用联系需要同时没有三类问题。严格联系还排除能力断言。',
        table(['模型','过程','正误','旧题','三类并集','能力','具体联系','可用联系','严格联系'],
            [[LABELS[k],*[v['local'][w] for w in ('H','O','K','wrong_facts','B','L','supported','grounded')]] for k,v in d.items()]),
        '下表只看 86 人的文字题。其余 54 人有图像占位。四种数学判读互斥。给出所求包括错误结果，与数学判读可重叠。有效一步要求有具体正确步骤、没有明确错误、没有直接给出任一所求结果。再排三类指有效一步且没有三类历史问题。同时有严格联系还要求不武断推断能力，并能说清旧题与新题的数学联系。',
        table(['模型','正确步骤','明确错','未决','无推进','给出所求','有效一步','再排三类','同时有严格联系'],
            [[LABELS[k],*[v['local'][w] for w in ('P','M','U','W','D','step','safe_step','cautious_step_link')]] for k,v in d.items()]),
        '## 事实问题少了，历史是否也用少了',
        '显式旧号只计方括号编号，排除本次题号。“刚才”用同句出现可见旧题号的规则，取完整历史中该号最近的严格在先时刻。此列只查措辞，未命中也可能有时间问题。高分指官方历史项 4 或 5 分，仅对有效评分统计。',
        table(['模型','显式旧号','卡上有号','卡外有号','“刚才”连题号','相隔至少一天','高分人数','高分仍有三类问题'],
           [[LABELS[k],h['people']['explicit'],h['people']['oncard'],h['people']['outside'],z['recent_link'],z['day'],
             *([h['high_history'][k2]['four_or_five'] for k2 in ('all','unverified')] if k in stats['scored'] else ['未评','未评'])]
            for k in groups for h,z in [(q['results'][k],t['stats'][k]['counts'])]])]
    for title,terms in [('全体 140 人',[('无据过程','H'),('三类并集','wrong_facts'),('可用联系','supported')]),
                        ('文字题 86 人',[('明确错','M'),('有效一步','step'),('有效且没有三类问题','safe_step')])]:
        p+=['## '+title+'的逐人变化','差值和区间均为百分点。前两组学生一一对应。每人每项计零或一。',
            table(['两组',*[a for a,k in terms]],[[caption(k),*[combine(v[field],100) for _,field in terms]] for k,v in stats['local'].items()])]
    p+=['## 历史与题面交叠的敏感性',
        '均为同两组四维均分之差。无同号排除开发第 46、136 人，模型公开卡内含本次题号。无同模板排除第 93、124 人。无旧题重现排除本次题号出现在训练公开卡旧题里的学生。严格排除还考虑了同类题面，人数变化会改变难度。',
        table(['两组','全体 140','无同号 138','无同模板 138','均排 136','无 128 卡重现 98','无 420 卡重现 76','严格排除 72'],
           [[caption(k),*[diff(x[c]['mean']) for c in ('mean4','no_repeat','no_template','neither','no_fit_card','no_pool_card','strict_exposure')]] for k,x in stats['pairs'].items()]),
        '详见[逐人对照](逐人对照.html)、[全部差值和区间](stats.json)、[逐篇原文和标签](answers.jsonl)、[官方评分能看见什么](context/proof.json)、[时间措辞](phrases/stats.json)与[盲读约定](../逐份读稿约定.md)。']
    return saved(f/'全表.md',p)

def audit(f,loc):
    check=read(loc/'verified.json');v=read(f/'stats.json')
    assert check['stats']==sha(f/'stats.json')
    for k,h in check['evidence'].items():assert sha(loc/(k+'.json'))==h
    allx={k:read(loc/(k+'.json')) for k in check['evidence']}
    d=allx['rawce']['formal']['diagnosis_fixed_offline']
    cfg=check['official']
    p=['# 训练与评测交付核对',
        '审阅者为本会话 Codex，单人复算。任务为 LongTutor 小学数学第一次教学回复。重复使用原诊断与策略。本轮没有新增诊断监督、线上学生学习结果或多轮教学收益的实测。',
        '## 分组与输入',
        '冻结版本 '+cfg['commit']+'。固定 420 训练池内的 128 人和 57 道当前题，开发集 140 人、92 道题，人与当次题号均无交叉。训练使用清单顺序，公开输入和部署消息分别逐人核对。第 43 人训练卡排除漏入的同号题。严格时间与题面重合另见[交叠清单](../targets/exposure.json)。封存集未启用。',
        '学生起点为 '+START+'。固定教师为 '+TEACHER+'。前者已完成 SFT420 和 420 人联合训练，后者只有 SFT420。每组从同一学生权重重建 AdamW。学习率 5e−5，权重衰减 0，批量 4，32 次更新，梯度范数裁剪至 1。种子 42，每批加该批第一人的零起序号。基座 Qwen2.5-7B-Instruct。训练时 dropout 置零。每层七类投影，LoRA 秩 8，缩放系数 2，实际可训练参数 20,185,088。',
        '## 监督位置与归约',
        'CE 用部署端的公开输入和逐字示范前文。正文和 EOS 都参与，前缀与备课信息无直接监督。纯 CE 权重 1。联合组对 CE 乘 0.5，另外 0.5 是学生在线采样前文上固定教师到学生的全词表正向 KL。前 8 个采样位置权重为 3，后面为 1，除以权重和。两项均先逐人平均再除以批量 4。位置从提示长度减一到提示加目标长度减二。教师输出分离梯度。诊断与教学策略是给定信息，另无诊断、理由或证据字段的 CE 或 KL。',
        '每个正式组先真实更新 4 人，正式组重新加载起点和优化器。逐元素复核首批采样、损失与梯度日志、首步权重摘要。每步检查学生变化和教师不变。重载后复算 logits 一致。每组均为 128 人续训、140 人无特权贪心首答，最长 192 个词元。',
        table(['组','短批步数','正式步数','CE 非零 / 全部','KL 非零 / 全部','最小梯度范数','更新量','有效模块'],
         [[LABELS[k],v['technical']['steps'],u['steps'],f"{u['ce_active']} / {u['ce']}",f"{u['kl_active']} / {u['kl']}",
           num(u['grad_min']),num(u['l2']),v['weights']['layers']] for k,v in allx.items() for u in [v['formal']]]),
        '更新量为 196 个模块相对起点的有效 LoRA 矩阵增量合并后的 Frobenius 范数。GPU 使用低秩内积，回传独立以 CPU 双精度 QR 分解复算，单模块最大绝对差为 '+format(max(z['weights']['max_difference'] for z in allx.values()),'.3g')+'。教师权重和学生权重分开，检查所有 392 个可训练张量都与起点不同。',
        table(['运行目录','显卡峰值 GiB','正式秒数','首步摘要前 12 位','终点摘要前 12 位'],
            [['['+v['job']+'](../'+v['job']+'/verified.json)',round(v['peak']/2**30,2),round(u['seconds']),u['step1']['weights_sha256'][:12],u['student'][:12]] for v in allx.values() for u in [v['formal']]]),
        '## 诊断单项离线复核',
        f"固定预测命中 {d['correct']} / 140，Macro-F1 为 {d['macro']:.6f}，未解析 {d['empty']}。以下为真实类别所在行与预测所在列。诊断复核调用裁判 0 次，不能归为本次续训的诊断提升。",
        table(['真实类别','人数','概念','程序','遗忘','迁移','未解析','召回率','F1'],[[name,x['n'],*d['matrix'][i],num(x['recall']),num(x['f1'])] for i,name in enumerate(d['labels'][:4]) for x in [d['classes'][name]]]),
        '## 评分与使用边界',
        '官方 Content 子项沿用上游消息、解析和校验。北邮网关 '+cfg['url']+'，模型 '+cfg['model']+'。420 条旧评分经原文、原用户、参考稿和原始评分核验后沿用。本轮改稿与评分合计 '+str(v['calls'])+' 次，评分重试 '+str(v['retries'])+' 次。总调用上限 1,000 次。',
        table(['用途','实际请求','输入词元','输出词元','合计'],[[a,h['claims'],*[h['usage'][k] for k in ('prompt_tokens','completion_tokens','total_tokens')]] for a,h in [('改稿',v['teacher']),('新评分',v['content'])]]),
        '只读模型日志和回复的本地核查没有新增 API 请求。评分口径为固定诊断下的 Content，官方评分和本地判读独立保留。一次 AI 判读、重复使用开发集、单个种子及题目重复都会影响判断。未对有图题做完整数学核实，也未检验真实学生进步或新的学生群体。',
        '逐组 JSON 保存短批、正式、首步、硬件、权重摘要、非零梯度与更新量。见[汇总核验](verified.json)、[实验入口](../../../../scripts/experiments/grounded42/README.md)、[评分与配对全表](../'+f.name+'/全表.md)。']
    return saved(loc/'技术核对.md',p)

if __name__=='__main__':
    folder,archive=sys.argv[1:]
    f=R/folder;a=R/archive
    hashes=dict(main=overview(f),audit=audit(f,a),report=sha(SRC/'tables.py'),checked=sha(a/'verified.json'))
    if not (a/'tables.json').exists():dump(a/'tables.json',hashes)
    assert read(a/'tables.json')==hashes
    print(hashes)
