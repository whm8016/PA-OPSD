"""Prepare a brief dataset comparison. Missing scores remain explicit."""
from . import *
import sys
from collections import Counter
from statistics import mean
def avg(v):
    return '缺失' if v is None else f'{v:.3f}'
def main(tag):
    root=D/tag
    g=read(root/'summary.json')
    z=read(root/'audit.json')
    v=list(rows(root/'cases.jsonl'))
    s=list(rows(root/'scores.jsonl'))
    assert len(s)==128 and len(v)==420 and len(read(root/'browser.json')['results'])==3
    arms={'v1':'短稿','v2':'局部修订'}
    c=g['v2_minus_v1']['content']
    b=g['full_content_difference_bounds']
    question_checks=read(D/'math01/controls.json')
    keys=['history_score','strategy_score','coherence_score','comprehension_score','content','overall_score']
    table=[]
    for name,title in arms.items():
        table.append('|'+title+'|'+str(g[name]['content']['n'])+'/128|'+'|'.join(avg(g[name][k]['mean']) for k in keys)+'|')
    table.append('|局改减短稿的同人差|'+str(c['valid'])+'/128|'+'|'.join(avg(g['v2_minus_v1'][k].get('mean')) for k in keys)+'|')
    screening=[]
    for name,title in [('raw','原稿'),*arms.items()]:
        a=g[name]
        screening.append(f"|{title}|{a['ic']['n']}/128|{avg(a['ic']['mean'])}|{a['ic_all'].get('5',0)}|{a['ic_status'].get('insufficient',0)}|{a['ic_status'].get('no_content',0)}|{a['ic_status'].get('failed',0)}|")
    checks=[]
    for i,issue,action in [
       (120,'以 AB 当底，却问 AF 和 BC 哪个是对应的高。图上 AF 垂直 BC。','改为先找与 AF 垂直的底。用 12×18 复算面积 216，若以 AB＝20 当底，对应高为 10.8。'),
       (271,'表中从 7 开始按列连续递增。原文按行排数。','每列 5 个数。72 在第 1 行第 14 列，第 4 行第 22 列是 115。'),
       (420,'把两组三角形交叠的六边形说成所有三角形共用顶点。','按使用外边数分类。复算用两条、一条和零条外边的三角形有 6、18、8 个，共 32 个。')]:
        x=v[i-1];r=x['panel_scores']
        assert str(i) in question_checks
        checks.append(f"|{i}|{issue}|{action}|{r['raw'].get('ic','缺失')}|")
    sub=[]
    for k,t in [('text','纯文字'),('image','含图占位符'),('outside','原稿提到卡外题'),('no_outside','未发现卡外编号'),('initial_flag','原初审三类重点'),('rest','其余'),('long','局改超过192词元'),('within192','局改不超过192词元')]:
        x=g['descriptive_subgroups'][k]
        sub.append(f"|{t}|{x['valid']}/{x['denominator']}|{avg(x.get('mean'))}|")
    cause='、'.join(str(i)for i in g['unscored']['v1']) or '无'
    cause2='、'.join(str(i)for i in g['unscored']['v2']) or '无'
    tally=[]
    for name,a in g['ledger'].items():
        tally.append(f"|{dict(arms,ic='IC 批量',recovery='短稿剩余缺项').get(name,name)}|{a['attempts']}|{a['responses']}|{a['errors']}|{a['usage']['total_tokens']:,}|")
    known=g['usage']
    def join(x):return '\n'.join(x)
    text=f"""# 哪一版更适合作为教学示范

**建议把局部修订稿作为后续 SFT 的数据候选。** 同一批学生、同一张卡下，局改保留了更多原稿内容，Content 的四维均值也更高。原稿是裁判的参考，因此更像原文可能得分更高。实际数学正确性、对学生的帮助和训练收益需要各自证据。

[逐条核查及原图](逐条核查.html) · [420 人清洗记录](../README.md) · [评分原表](scores.jsonl) · [汇总和界限](summary.json) · [流程](../../../../scripts/experiments/minimal420/README.md)

## 1　同题 Content

固定训练池 128 人，来自 420 人中原有的 fit 名单。原稿作为共同参考，不对自身给分。使用 LongTutor 固定版本的原始 Content 函数及北邮 deepseek-v4-flash，按标准空白规范化。裁判看到的是两段文字，没有学生完整历史、原图或数学证明。这是训练示范的比较。未启动模型训练，新增开发集独立首答 0 人。

|版本|有效人数|历史利用|策略|连贯|易懂|四维均值|独立总体分|
|---|---:|---:|---:|---:|---:|---:|---:|
{join(table)}

四维均值按人等权，独立总体不计入均值。共同有效 {c['valid']} 人、{c['clusters']} 个当前题号。局改高 {c['win']}、相同 {c['tie']}、低 {c['loss']}。按题号整簇有放回抽样 20,000 次，种子 42，配对均值差 {avg(c['mean'])}，描述性 95% 区间 [{avg(c['ci'][0])}, {avg(c['ci'][1])}]。缺分在 1 至 5 范围内取最不利或最有利值，128 人的平均差界限为 [{avg(b[0])}, {avg(b[1])}]。短稿缺失的原始行号为{cause}。局改缺失的原始行号为{cause2}。失败留在总分母，不用手修 JSON。

|探索性分组|同人有效 / 组内总人数|四维均值差|
|---|---:|---:|
{join(sub)}

三类重点指先前标出的事实或数学冲突、完整或部分代答、无依据过程用时或统计。子组重叠，未做多重检验。**这 128 人里没有一张原始空卡。** 补入的 15 人和第 391 条不能用这一比较证明收益。实际开发 140 人应用两条新规则均未触发，不能据此判断泛化。

### 为什么个别示范会降分

在逐条核查页选择“局改 Content 低于短稿”可看全部降分记录。下列例子来自评分后定向复核，未按得分改写任何已评分文字。

- 第 25 行从菱形对角线的垂直过渡到底与高的垂直，数学上说得通，但可能让学生混淆两套面积公式。若使用这条历史，可追问“这次要找的是哪两条线互相垂直”，再说明底和高的关系。这类问题值得继续查。
- 第 54 行只问帐篷总数。左侧六行分别为 2、0、2、0、2、1，逐行相加可直接复核。裁判却认为按行求和与总数无关。见[原图](../../../../data/xes3g5m/official/XES3G5M/metadata/images/question_1529-image_0.png)。
- 第 234 行裁判提到局改没有给过去题号或确切时间，还把留给学生辨认对应底边当作缺点。可从卡中识别旧题时，题意已经足以回顾，无需为了得分把内部题号写回对话。
- 第 271 行由短稿的 {avg(v[270]['panel_scores']['v1']['content'])} 降到局改的 {avg(v[270]['panel_scores']['v2']['content'])}。裁判沿用原稿的按行递增假设，把正确的逐列定位当成了错误。下表列出原图和复算。

## 2　数学正确性批量筛查

使用项目 IC 量表。每次请求混入三个版本各两份，六个学生和题号互异，不给版本标签。题面、可用旧题、原始 Gold 和待判文本分别对应每一份。模型可看到同批其他题，且原稿组的 GOLD 和待判文本相同。与以往单答 IC 的提示和上下文不同，不并表。

|版本|有效人数|批量 IC|满分|证据不足|无可评内容|失败|
|---|---:|---:|---:|---:|---:|---:|
{join(screening)}

**本次批量 IC 出现明显的满分集中，不能据此验收。** 选取此前已发现问题的三道题作为已知错例，分别对照原图和数学关系。即使是原文明确误读图形，裁判也可能按参考或缺失图像的假设放行。此检查不能分离批量、缺图和参考偏差各自的影响，不能外推为历史单答 IC 的错误率。

|原始行|原稿问题|局改与复算依据|原稿批量 IC|
|---|---|---|---:|
{join(checks)}

第 120、420 条的原图分别见[平行四边形](figure120.png)、[六边形](figure420.png)。第 271 条见[数表](../../../../data/xes3g5m/official/XES3G5M/metadata/images/question_1516-image_0.png)。手动读取图中关系后，[程序复算](../math01/controls.json)核了底高、数列和三角形边的组合。第 420 条将图中 12 条线段三三取出，验证三个不同交点落在线段上，保留[32 个有效三角形](../math01/triangles.jsonl)。这是定向核错，不能用三例计算全体准确率。另查历史事实、代答及下一步，不能依赖分数自动改稿。

## 3　调用与留痕

|环节|已登记尝试|收到响应|网络或服务错误|已知词元|
|---|---:|---:|---:|---:|
{join(tally)}

新增 {g['calls']} 次，含失败和重试。连同此前 656 次共 {g['combined']} 次。收到用量的记录合计 {known:,} 词元。超时没有完整用量回执，不能据此推算人民币金额。仅使用北邮网关。计数中的响应含格式不合规者。官方原函数的解析与重试均按本次留存参数回放。未改动上游仓库。

审阅者为 Codex 分片编辑与交叉核查，DeepSeek 仅用于本次评分。旧开发集结果另见[离线审计](../../score_alignment420_20261222_r1/README.md)。本次没有新增开发推理、诊断评测、梯度实测或教师权重变更，不能由示范分数断言学生模型已经变好。
"""
    with (root/'结果.md').open('x',encoding='utf8') as f:f.write(text)
    print(g['calls'],g['usage'],table,screening,c)
if __name__=='__main__':main(sys.argv[1])
