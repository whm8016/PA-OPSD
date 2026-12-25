"""Word research log, sourced from immutable local receipts. Output to a new file only."""
from pathlib import Path
import sys,json,datetime
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.enum.text import WD_ALIGN_PARAGRAPH
D=Path('outputs/pa_opsd/live_harness_20261222_r1')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def get(name):return read(D/name)
s=get('score01/scores.json')
metrics=s['dev420']['metrics']
d=Document()
sect=d.sections[0]
sect.page_height=Inches(11);sect.page_width=Inches(8.5)
sect.top_margin=sect.bottom_margin=sect.left_margin=sect.right_margin=Inches(1)
for k,size in [('Normal',12),('Title',18),('Heading 1',15),('Heading 2',13),('Header',10),('Footer',10)]:
    style=d.styles[k];style.font.name='Times New Roman';style.font.size=Pt(size)
    style.font.color.rgb=RGBColor.from_string('000000')
    ff=style.element.rPr.rFonts
    for a in list(ff.attrib):del ff.attrib[a]
    for attr in ['ascii','hAnsi','cs']:ff.set(qn('w:'+attr),'Times New Roman')
    ff.set(qn('w:eastAsia'),'宋体' if k=='Normal' else '微软雅黑')
    pf=style.paragraph_format;pf.line_spacing=1.1;pf.space_after=Pt(6);pf.space_before=Pt(8 if 'Heading' in k else 0)
    if k.startswith('Heading') or k=='Title':style.font.bold=True
for x in d.styles['Title'].element.xpath('./w:pPr/w:pBdr'):x.getparent().remove(x)
sect.header.paragraphs[0].text='LongTutor     学情卡与历史检索实验记录                                      研究一'
ft=sect.footer.paragraphs[0];ft.alignment=1
f=O('w:fldSimple');f.set(qn('w:instr'),'PAGE');ft._p.append(f)
def link(p,title,url):
    if not str(url).startswith('https://'):
        assert Path(url).exists(),url
        url=Path(url).resolve().as_uri()
    l=O('w:hyperlink');l.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=O('w:r');pr=O('w:rPr');color=O('w:color');color.set(qn('w:val'),'22577B');pr.append(color);r.append(pr)
    text=O('w:t');text.text=title;r.append(text);l.append(r);p._p.append(l)
def p(t):return d.add_paragraph(t)
def h(t):return d.add_heading(t,2)
def page(t):
    x=d.add_heading(t,1);x.paragraph_format.page_break_before=True
def table(header,body,widths,nums=()):
    tb=d.add_table(rows=0,cols=len(widths));tb.autofit=False
    for col,w in zip(tb.columns,widths):col.width=Inches(w)
    pr=tb._tbl.tblPr;b=O('w:tblBorders')
    for pos in ('top','bottom','left','right','insideH','insideV'):
        item=O('w:'+pos)
        for a,v in [('val','single'),('sz','4'),('color','D9D9D9')]:item.set(qn('w:'+a),v)
        b.append(item)
    pr.append(b)
    for i,values in enumerate([header,*body]):
        row=tb.add_row();prop=row._tr.get_or_add_trPr();prop.append(O('w:cantSplit'))
        if i==0:prop.append(O('w:tblHeader'))
        for j,(cell,val) in enumerate(zip(row.cells,values)):
            cell.width=Inches(widths[j])
            if not i or i%2==0:
                sh=O('w:shd');sh.set(qn('w:fill'),'DCE7F0' if not i else 'F3F6F8');cell._tc.get_or_add_tcPr().append(sh)
            q=cell.paragraphs[0];q.paragraph_format.space_before=Pt(3);q.paragraph_format.space_after=Pt(3)
            if j in nums:q.alignment=2
            z=q.add_run(str(val));z.font.size=Pt(10.5);z.bold=not i
def sources(items):
    q=p('')
    for i,(label,file) in enumerate(items):
        if i:q.add_run('    ')
        link(q,label,D/file)
d.add_paragraph('LongTutor 学情卡与历史检索｜Harness 2.0','Title')
p('2026 年 12 月 22 日　固定训练池 420 人，开发集 140 人。第 1–3 页是本轮结论，后续保留上一版实验记录。')
h('为什么恢复同一时间戳的历史')
p('LongTutor 按交互顺序生成样本。先定位最后一次错答，截取截至该次错答的连续 200 条，取最后一条为当前题，前 199 条为历史。官方没有要求历史时间戳严格小于当前题时间。上一版的严格筛选误删了合法证据。')
p('第 30 人第 199 条为题 242，学生答对。第 200 条为题 1525，学生答错。两条都记为 2021 年 5 月 9 日 07 时 00 分 25 秒。新版把 242 放回主卡。可以说此前做过，不能从相同时间戳推断做题速度。')
table(['划分','逐条核对','同刻人数','同刻保留','当前题后同刻排除'],[['训练 420 人','84,000','205','484','284'],['开发 140 人','28,000','72','201','119']],[1.3,1.14,1.1,1.1,1.86],[1,2,3,4])
p('末列来自原始日志窗口外。直接取时间不晚于当前题的全部记录，会把其中一些后续作答带入。部署必须先按事件位置截断，再保留同刻记录。缺乏可靠顺序时采取保守时间规则。')
h('核查依据')
p('固定提交 ba40af3 的序列、原始 XES 日志、缓存历史和全部公开消息逐人一致。本地工作副本中有一条题号为 0/124057，固定提交和原始记录均为 4057。改从 Git 直接读取固定版本，保留本地文件。')
q=p('官方资料　')
link(q,'ACL 2026 论文','https://aclanthology.org/2026.acl-long.1371/')
q.add_run('　')
link(q,'200 条截窗','https://github.com/liano3/LongTutor/blob/ba40af3b9e976f5960c42a15a645c0e9c3a7d718/scripts/data_processing.py#L133-L150')
q.add_run('　')
link(q,'前缀取法','https://github.com/liano3/LongTutor/blob/ba40af3b9e976f5960c42a15a645c0e9c3a7d718/scripts/compute_history_stats.py#L113-L151')
R=D.parent/'official_harness_20261222_r2'
def refs2(items):sources([(t,R.resolve()/s) for t,s in items])
refs2([('逐人原序核验','source02/verified.jsonl'),('核查汇总','source02/status.json'),('使用与复算','README.md')])

page('新版主卡　每位学生优先展示一道题')
p('恢复同刻历史后，420 人中有 338 人给出 392 项可核实的旧题监督。35 维排序器重新从零拟合，损失从 1789.11 降到 369.55。训练学生使用五折折外预测，开发学生使用 420 人训练池拟合的模型。诊断器也按新前缀重训。')
h('开发集按相同的 132 项明确引用比较')
m2=read(R/'audit01/summary.json')['dev']
table(['方案','展示条数','命中 / 132','有命中 / 112','找全 / 112','相等 / 112'],
      [[s,*[m2[k][q] for q in ('offers','hit','any','all','exact')]] for k,s in [('strict','旧严格增强卡'),('top1','固定一题'),('top3','固定三题'),('compact','新版主卡'),('sft420_all','含兼容记录')]],
      [1.46,.88,1,1.12,1.03,1.01],[1,2,3,4,5])
p('112 人写明旧题号，共 132 项。另 28 人没有明确题号，仍参加构卡和诊断。新版主卡中 86 人展示一题，53 人展示两题，第 21 人仅有统计。第 46 人找回 1034 和 1036，第 107 人找回 1360，第 124 人仍漏掉 2125 和 2131。')
p('相较旧严格增强卡，同刻引用从 0/45 升至 40/45，更早的引用从 76/87 降至 63/87。主卡用较低的候选覆盖换取更少的额外选题。上一版单独补同刻位置命中 106 项，但展示了 476 条。不能把总收益全部算到排序模型。')
h('如何决定是否保留第二题')
p('候选先通过知识点、关系或题干重合筛选。固定 128 人折外预测中，双候选找回 100 项。选择能保留至少九成命中的最大网格阈值 0.15，保留 91 项。阈值 0.25 的初版在开发集只找回 95 项。方案选择参考过开发集，未使用封存集。')
p('诊断单项离线复核从 81/140 回到 111/140，Macro-F1 为 72.27%。回忆失败、概念缺口、步骤错误、迁移不足分别命中 30/30、16/25、59/71、6/14。迁移不足仍有 7 人被分为步骤错误。')
refs2([('140 人明细','audit01/dev.csv'),('全指标与混淆矩阵','audit01/summary.json'),('128 人阈值','fit128/grid.json')])

page('隐式引用怎样核查，旧训练稿怎样接入')
h('无题号时，先核对文字和时间，再查模型看过什么')
p('对 28 位未写旧题号的学生，先从回复里提取日期、时刻、物品名称和题干短语，回看本人 199 条历史。5 人有较具体的定位线索，20 人只有弱线索或多种解释，3 人缺少具体指代。主卡与定位线索共同支持其中 4 人的 5 条事件，均保留为候选。')
p('第 6 人说“刚才那道乒乓球的问题”，指向第 199 条题 1104。第 57 人提到 3 月 27 日分苹果和巧克力，分别对应题 433、426。第 40 人说 07:11 做对过类似题，当时有 2713、2712 两条正确记录，即使卡里只有 2712，也不能断言金标只指它。')
p('遮住 112 人的题号复测，仅用文字和时间找到 12 个候选，10 个符合原引用。再与主卡交叉检查剩 11 个，其中 10 个符合。覆盖有限，仍然会误认。隐式线索只供复核，不充当检索标签。')
h('同一入口的两种用法')
p('compact 用于精简检索。开发提示中位数 482.5 词元。若直接接上旧稿，146 份示范会缺失已标识证据。因此采用旧 420 份正文时，训练、推理都用 sft420 模式。该模式从公开历史按原规则生成补充核对记录，开发提示中位数 794.5 词元。')
p('两种模式均重放训练 420 人和开发 140 人。兼容模式中 354 份已标历史的示范全部保留原始事件。正文加结束符仍为 69,574 词元。与旧严格版相比，107 份训练输入的诊断改变，旧稿策略是否匹配仍需另验。')
p('旧模型两组各 140 份首答均无方括号异题号。自然语言回查分别检出 25 和 22 份潜在线索。新版本没有启动 7B 训练或 Content 评分，不能据此判断教学质量。')
refs2([('部署包','release02/bundle'),('420 人证据核查','audit01/train.csv'),('复验','test01/verified.json'),('词元与首答','check01/summary.json')])

page('历史记录｜第一版学情卡与消融')

p('2026 年 12 月 22 日　研究记录　固定训练 420 人，开发 140 人')
p('140 人全部构卡。补查两处未加方括号的题号后，74 人有时间严格在先的明确引用。增强卡为其中 68 人找回至少一题，65 人找全。计入同刻引用后，增强卡仅命中 76/132。教学效果仍待核验。')
h('一、为什么需要重做消融')
table(['比较项','11 月全历史 SFT','12 月学情卡 SFT'],[
['输入','每人 199 条历史','统计与至多 4 条作答'],
['诊断及策略','模型在回答中生成','外置诊断与策略映射'],
['监督与生成','完整 JSON，最多 3,000 词元','仅教学正文，最多 192 词元'],
['学习率','0.00002','0.00005'],['历史利用 / 5','1.029','2.564'],['四维均分 / 5','1.921','2.782']],[1.43,2.55,2.52])
p('两次训练均为 420 人、105 步。早期训练文件与回执相符，按人对齐后，每条当前题和 199 条历史都与现有池一致。0.861 分的差异同时包含诊断、监督目标和生成预算的变化，无法分摊到学情卡。')
sources([('早期复评','../content_opd_vs_gold_sft_20261212_r1/结果.md'),('学情卡对照','../matched420_bupt_20261215_r1/结果.md'),('原始数据回查','../card_rank_20261222_r1/检索与学情卡方案.md')])
h('二、本轮统一的输入流程')
p('系统接收官方消息中的当前题、作答历史和记忆问题，也可接收单个新学生的题目与历史。程序过滤时间和正误，查询知识点路径，计算学生状态，排序并回填旧题，再预测诊断和对应的教学策略。Qwen 只接收公开的系统与用户消息，生成教学正文。记忆问答不在此次正文任务内。')
p('训练时用分组五折的折外预测构卡。部署时用全训练池拟合的参数和同一个特征函数。金标只进入训练标签和事后核对。新学生无须有参考回复，推理也不需要教师备课材料。')
sources([('统一入口','../../../scripts/experiments/history_retrieval420/live.py'),('训练入口','../../../scripts/experiments/history_retrieval420/live_fit.py'),('公开输入复核','score01/verified.json')])

page('三、检索器如何学习选择旧题')
p('对当前学生每一条合规作答构造特征向量 x，计算分数 s = wᵀx，再在该学生所有候选中做 softmax。标注提到多道旧题时，目标权重在题号间均分。同一题号出现多次时再分到对应事件。训练最小化交叉熵加 L2 正则，拟合专家的选择偏好。')
h('26 个旧特征与 9 个新特征')
table(['特征组','数量','包含的信息'],[
['旧版基础','18','标签与题干重合、运算词、作答正误、时间、列表位置、题型及交互项。'],
['旧版相对比较','8','全体及正误组内的相似度最高标记，BM25 和知识点排名第一标记。'],
['新增知识树','3','公共标签可验证的共享路径深度、相同叶节点路径、共同父路径。'],
['新增数学线索','6','细标签、题型规则、数学关系重叠与是否命中、数字替换后的题干相似度及交互项。']],[1.5,.65,4.35],[1])
p('26 项是项目手工定义的特征。拟合的权重会随训练数据变化。新增的数学线索依赖文字规则，例如区分“几倍多”和“几倍少”。只有插图占位符的题可能缺失关键信息。模型没有读到学生草稿，无法由正误推出其解法。')
h('训练信号与分组')
p('固定 128 人探索中有 81 人提供可核对旧题号。正式 420 人中，248 人共提供 288 个引用，另 172 人没有这类排序监督。按学生、题号、题干与历史指纹隔离折。诊断模型单独使用全部训练人的四分类标签。')
w=get('fit420a/weights.json')['rank']
p(f"35 维排序器从零权重出发，优化 {w['iterations']} 次，目标函数从 {w['initial']:.2f} 降到 {w['loss']:.2f}，最终梯度范数 {w['final_grad']:.5f}。这是排序器训练，未在该步骤更新 Qwen。")
sources([('权重与梯度','fit420a/weights.json'),('分折与特征','fit420a/config.json'),('训练逐人复核','score01/train420.jsonl')])

page('四、原评测只统计方括号中的旧题号')
p('原程序按方括号从 110 人的金标中识别出 130 个旧题号，其中 45 个只能查到同刻作答。严格在先可评的为 72 人、85 个题号。另 38 人只命中同刻记录，30 人没有方括号旧题号。下页补充两处漏识别。新学生接入与离线构卡逐人相符，覆盖 140/140。')
def vals(k):
    v=metrics[k];return [v[t] for t in ('offers','first','hit','all','exact')]
table(['排序或展示规则','条数','首位','题号','全覆盖','相等'],[[title,*vals(k)] for k,title in [
('old','原卡'),('rule','规则前三'),('legacy26','重训 26 维'),('rank','新增至 35 维'),('mix','过滤后前三'),('one','只给第一条'),('dynamic','分数阈值选题'),('retain','保留原卡并补位')]], [2.07,.8,.79,.83,1.17,.84],[1,2,3,4,5])
p('条数为全 140 人合计。首位、全覆盖、集合相等的分母均为 72 人，题号召回的分母是 85。全覆盖允许多选，相等要求没有多选。61 人只点名一题，固定三条容易在集合相等上吃亏。')
h('新特征带来的收益有多大')
p('固定三条时，35 维比重训的 26 维多找回 1 个题号，首位同为 48 人。去掉位置后为 74 个，去掉时间为 72 个，去掉正误为 69 个，去掉知识树为 73 个，去掉数学线索为 72 个。尚不能证明模型已经理解数学迁移。')
p('保留式补位提高 18.8 个百分点。按 92 道当前题聚类重采样 10,000 次，描述性 95% 区间为 9.9 至 29.1 个百分点。它也多展示了 79 条历史。旧有文字筛读中能确认数学联系的 60 个金标题，原卡命中 41 个，补位后 53 个。该筛读未经独立人工复核。')
sources([('完整分母','score01/scores.json'),('逐人记录','score01/dev420.jsonl'),('配对区间','checks01/paired.json')])

page('补充核对　140 人的金标与卡片逐条对账')
p('同一学生多次提到同一旧题只计一次。第 65 人写“刚才你在1936题里能准确辨认出三角形的特征”，第 128 人写“刚才你在3580题里算平行四边形面积算得特别准”。两题都在原卡和增强卡中。补识别题号不代表认可“刚才”或有关能力的判断。')
h('从 140 人到 87 个可评引用')
p('74 人至少提到一题严格早于当前作答的旧题。其中 63 人提一题、9 人提两题、2 人提三题，共 87 个。另 38 人只提同刻旧题，28 人未识别到明确旧题号。第 6 人用“刚才那道乒乓球的问题”指代旧题，没有写编号。所有人仍参加构卡、诊断和生成。')
cov=get('coverage01/summary.json')['methods']
table(['方法','历史条数','题号 / 87','至少一题 / 74','找全 / 74','相等 / 74'],
      [[title,*[cov[k][v] for v in ('offers','hit','any','all','exact')]] for k,title in [('old','原卡'),('legacy26','26 维前三'),('rank','35 维前三'),('retain','增强卡')]],
      [1.29,.91,1.02,1.31,.99,.98],[1,2,3,4,5])
p('35 维前三覆盖 140 人。增强卡保留原有记录，按分数补入有明确线索的候选，再排序。136 人有具体作答，第 21、30、44、116 人只有统计。全中 65 人，部分命中 3 人，全漏 6 人。多放入的题可能相关，不能由此认定它们都是错误。')
h('11 个漏题在哪里丢失')
p('6 个没进初筛后的前四，3 个未通过补位条件，2 个因四格满而被挤掉。第 107 人所引 1360 排在第一，但缺少规定的细标签、题型线索或相同叶路径。第 46 人所引 1036 进了前四，保留三条原记录后，唯一空位给了 1034。')
sources([('逐人明细和原话','coverage01/detail.csv'),('计数汇总','coverage01/summary.json'),('候选顺序与分数','score01/dev420.jsonl')])

page('补充实验　同一时间戳的题能否进入卡片')
p('112 人的 132 个明确引用中，87 个有更早记录，45 个仅在当前时间戳出现。后者涉及 41 人，其中 3 人还引用了严格在先的题。45 个全部在官方历史的最后五条内，30 个在第 199 条。当前算法在打分前就把同刻作答排除了。')
h('第 30 人为什么拿到空卡')
p('官方历史第 199 条是题 242，方程为 7x = 24 + 3x，作答正确。当前题 1525 是等式问题。两条时间都为 2021 年 5 月 9 日 07 时 00 分 25 秒。金标写“小朋友，刚才在[242]题里你表现得特别棒”。该题在官方历史中，严格时间规则排除了它，其他记录也没有通过选题条件。')
h('同一批 140 人，保持最多四条')
probe=get('prefix02/summary.json')
table(['选题规则','条数','更早 / 87','同刻 / 45','合计 / 132','有命中 / 112'],
      [[name,*[probe[key][k] for k in ('n','strict','tied','hit','any')]] for key,name in [('strict','现行增强卡'),('probe','留一个同刻位')]],
      [1.45,.63,1,1,1.08,1.34],[1,2,3,4,5])
p('探查组先读官方历史，取最后一条与当前题不同且有正误的同刻记录。若该题尚未入卡，留下原排序前三条，补上这条记录。71 人的卡发生变化。选择过程不读金标，选完才核分。该规则在查看开发集后提出，不能据此证明泛化或教学质量改善。')
p('只有在部署端能保证记录先后顺序时，才考虑让这类记录入卡，并标明同刻和记录位置。没有顺序保证时继续使用严格在先模式。本节为旧方案，官方序列核验后的最终规则见第 1–3 页。')
h('统一入口的复验范围')
p('固定 35 维特征顺序、权重、知识树、诊断器和相关代码校验值。重新从公开输入构卡，训练 420 人用对应折外模型，开发 140 人用全量拟合模型，全部与原消息一致。模拟修改权重文件后加载被拒绝。此核验只覆盖模型输入，生成效果另计。')
sources([('同刻对照','prefix02/summary.json'),('选择结果','prefix02/blind.jsonl'),('部署清单','deploy01/bundle/release.json'),('重放核验','deploy01/status.json')])

page('五、诊断下降与历史边界')
p('外置诊断与历史排序分别拟合。用同一分类器方案做两种训练前缀和两种推理前缀的交叉检查，保留同一批 140 人。以下为诊断单项离线复核，裁判 API 调用为零。')
table(['训练前缀','推理前缀','正确人数','Macro-F1'],[[a,b,str(v['correct'])+'/140',f"{v['macro_f1']:.2%}"] for (a,b),v in zip([('官方','官方'),('官方','严格在先'),('严格在先','官方'),('严格在先','严格在先')],get('checks01/diagnosis.json').values())],[1.8,1.7,1.5,1.5],[2,3])
p('官方前缀允许同一时间戳的先列记录。在当前规则下，证据、学情统计和诊断统一排除同刻记录。官方前缀的预测与旧版 140 人全部相符。去掉同刻信息会改变统计值，重训又会改变拟合参数。旧协议的分数不能沿用到新系统。')
h('严格在先的诊断混淆矩阵')
a=s['dev420']['diagnosis']
classes=['Recall Failure','Conceptual Gap','Procedural Error','Transfer Deficit']
names=['回忆失败','概念缺口','步骤错误','迁移不足']
table(['真实类别','回忆','概念','步骤','迁移','样本','召回率'],[[label,*[a['confusion'][k][j] for j in classes],a['classes'][k]['support'],f"{a['classes'][k]['correct']/a['classes'][k]['support']:.1%}"] for k,label in zip(classes,names)],[1.4,.79,.79,.79,.79,.79,1.15],[1,2,3,4,5,6])
p('行表示金标，列表示预测。步骤错误有 17 人被判断成回忆失败，迁移不足只有 4/14 人命中。相对旧 V2 输入，105 份训练诊断、40 份开发诊断发生变化。三组消融固定相同的新预测和策略，结果只能解释这一条件下的历史展示差异。')
sources([('四组诊断','checks01/diagnosis.json'),('逐人预测','checks01/predictions.jsonl')])


page('六、先找对，再看导师有没有用对')
p('开发第 4 人正在做被减数末尾多写一个零的题。曾经答对的 3812 涉及加数抄错，3814 涉及减数抄错，答错。原金标引用 3812。先前模型却夸奖了答错的 3814。新排序的第一条是 3812，最后一条是 2293。')
h('冻结模型的换序检验')
p('固定旧版 SFT420 权重、外置诊断及策略、解码上限 192 和批量 4。先对同一位学生选至多三条候选，再将候选顺序反转。每组 140 人，参数更新为零。只统计模型写明的方括号异题号，未写编号的口头转述无法靠这个指标核实。')
if (D/'order02/summary.json').exists():
    results=get('order02/summary.json');m=results['stats'];delta=results['delta']
    table(['条件','明确引用','金标命中','引用卡外题','达上限','平均词元'],[[label,v['any_cite'],v['gold'],v['outside'],v['cap'],f"{v['tokens']/140:.1f}"] for label,v in zip(['正序','逆序'],[m['mix'],m['reverse']])],[.82,1.1,1.1,1.35,.9,1.23],[1,2,3,4,5])
    p(f"金标命中要求编号在卡内且符合严格在先的原稿引用，分母 72 人。其余按 140 人统计。{delta['multi']} 人有多条候选，换序后 {delta['changed']} 人所引题号集合改变，{delta['follows_first']} 人两次都只引用了排第一的题。引用错答记录本身可以用于纠错，是否说反正误仍需逐句核对。")
    p('两次检索集合完全相同，均有 66/72 人的候选中包含至少一个金标题。反转后 12 人从命中变成未命中，另 3 人由未命中变成命中。顺序能影响旧模型引用哪道题。这个实验没有比较两种顺序的讲解质量。')
    sources([('汇总','order02/summary.json'),('正序原话','order02/mix.jsonl'),('逆序原话','order02/reverse.jsonl')])
else:p('两组完整回答回传后，按人对比卡内引用、卡外引用、截断和引用集合变化。')
h('为什么不直接换成前三条')
p('如果直接用过滤后的前三条替换训练卡，42 人会失去示范中明确引用的原始记录。只给第一道时会有 149 人失去依据。保留原卡后按分数补位与重排，354 份含明确历史引用的示范均保留其证据。此条件同时改变顺序和数量，需要与纯换序结果合看。')
p('训练第 391 条原来没有展开旧题，补位后找到 2201。三组均将“看来我们遇到了一位‘新朋友’——多边形的内角和”改为“这道题考的是多边形的内角和”，避免暗示首次接触。其余正文保持不变，原文件保留。')
sources([('单句修订','pack02/old/revision.json'),('旧模型换序实验','../harness_cross_20261216_r1/结果.md')])

page('七、模型生成的历史陈述可信吗')
p('对每个明确引用的非当前题号，先查模型当时能看到的卡片，再查本人完整 199 条记录。卡外题可能确实做过。即使全部记录都找不到，也只能判定现有输入无法支持这句话。')
g=get('guard02/findings.json')
table(['核验项目','正序 / 140','逆序 / 140'],[[name,len(g['mix'][key]),len(g['reverse'][key])] for name,key in [
('至少一个题号不在卡内','outside_card'),('至少一个题号在 199 条中也未出现','absent_prefix'),
('将卡内错答明确说成答对，规则检出','check_correct'),('错答附近出现表扬或掌握表述，待查','check_praise')]], [4.1,1.2,1.2],[1,2])
p('更正：此前的 17 人和 12 人指严格在先记录缺失，其中 7 人和 5 人有同刻记录。表中按完整 199 条重算。各行可能重叠。规则限方括号及附近短语，无法排除无编号的虚构经历。')
h('例一　只改候选顺序，表扬对象随之改变')
p('开发第 2 人，当前题 255。正序依次给出 242、244、243，回答为“刚才那道题[242]你做得非常棒！”逆序依次给出 243、244、242，回答为“刚才那道题[243]你做得非常棒！”两道旧题的记录都为错误。该学生的金标点名 242 和 244。命中 242 也不能支持这句表扬。')
h('例二　检索题真实存在，模型读反正误')
p('开发第 61 人，正序回复称“其实这道题和你之前做对的[4135]是一模一样的”。该学生只有一次 4135 作答，发生在 2021 年 5 月 22 日 07 时 46 分 51 秒，结果为错误。第 102 人的 4143 也出现相同方向的错误。')
h('例三　模型提及卡外题')
p('第 140 人正序展示 769、2119、1924。回复却说“刚才你在[3639]题里表现得非常棒”。线上入口现在对卡外题、完整前缀缺失和正误冲突输出风险标记。该检查不修改回复，正式评测保留原样。')
sources([('风险编号','guard02/findings.json'),('风险检查程序','../../../scripts/experiments/history_retrieval420/live_guard.py'),('正序逐句','guard02/mix.jsonl')])

page('八、正式学情卡消融与训练核验')
p('共同起点为 Qwen2.5-7B-Instruct 的 a09a354 基座，各组独立初始化 LoRA，种子 42。模型不读取金标诊断、标准解或教师备注。所有组保留同一份学生统计，仅改变展示给生成模型的历史记录。')
table(['组别','训练提示中位数','开发提示中位数','最长含预算'],[
['原卡','593.5','603.5','1,244'],['保留并重排补位','683.5','705.0','1,244'],['严格在先全历史','25,471.5','25,358.5','28,236']],[1.72,1.64,1.64,1.5],[1,2,3])
p('单位为 Qwen 词元。历史与统计均来自当前时刻之前。三组输入加目标或生成预算均未超过 32,768。每组目标为相同的 420 份回复和结束符，共 69,574 个监督词元。')
h('监督位置与更新')
p('输入按提示和右移一位的标准回复构造。只在回复与结束符位置计算交叉熵，先对一份回复平均，再对四份回复等权平均。学习率为 5×10⁻⁵，AdamW，梯度范数上限为 1。每组计划 105 步。无教师 KL，关闭适配器的前向只用于检查基座不变。')
p('真实短批使用训练前四人做一次更新，在开发前四人生成。核验直接梯度、可训练权重差、基座读出、保存重载及提示长度。正式组重新从基座开始，开发首答批量 1、上限 192。此处的短批仅验流程。')
def state(arm):
    tag='train03' if arm=='full' else 'train02'
    short=D/f'{tag}_{arm}_smoke'
    formal=D/f'{tag}_{arm}_formal'
    if (formal/'verified.json').exists():return '105 步已核验'
    if (formal/'progress.log').exists():
        txt=(formal/'progress.log').read_text(encoding='utf8')
        if 'DONE ' in txt and 'DONE 0' not in txt:return '中断，待复核'
        if '420 105' in txt:return '105 步，生成中'
        return '正式作业已发出'
    if (short/'verified.json').exists():return '已核验短批'
    if short.exists():return '短批待核验'
    return '已排队'
data=[]
for title,arm in [('原卡','old'),('重排补位','retain'),('全历史','full')]:
    tag='train03' if arm=='full' else 'train02'
    f=D/f'{tag}_{arm}_smoke/verified.json'
    rec=read(f) if f.exists() else {}
    data.append([title,state(arm),*(f"{rec[x]:.5f}" if x in rec else '待核验' for x in ['grad','first_change'])])
table(['组别','截至成稿时','短批梯度范数','LoRA 变化范数'],data,[1.16,2,1.66,1.68],[2,3])
p('截至 '+datetime.datetime.now().strftime('%Y-%m-%d %H:%M')+'，表内状态是一次快照。后续比较保留空答与截断，分别报告事实错误、历史利用、教学评分和计算开销。此处尚无正式 Content 结论。')
p('原卡组 140 份首答均非空，均未写方括号旧题号，仍有“之前那道求平行四边形面积的题”等指代。不能用题号缺失推断未利用历史。全历史首批显存不足后改用主机内存保存中间张量，未删数据。')
sources([('实时进度与回传','report02/status.json'),('输入校验','pack02/verified.json'),('全历史队列','queue_train03_21592/lane.json'),('两组卡片队列','queue_train02_21647/lane.json')])

page('九、论文依据与适用范围')
p('以下论文提供检索任务的设计依据。现有的 26 维排序、九项扩展、0.15 展示阈值及保留补位规则均为本项目实现。没有复现文献的训练数据、模型或原论文成绩。')
papers=read(D.parent/'card_rank_20261222_r1/exact01/papers.json')
for i,title,venue,body in [
(1,'LongTutor','ACL 2026','从真实学习轨迹分别考查取证、诊断和教学。本研究将卡片命中、实际引用和教学效果分开呈现。'),
(2,'MathNet','ICLR 2026','对竞赛数学题区分等价与结构相似。小学应用题中，数字和题材相似并不保证可沿用同一数量关系。'),
(0,'SABER-Math','EMNLP 2026','在高中数学候选池上利用解法摘要和分级相关性评估排序。这里借鉴独立评价检索的思路，部署不使用标准解。'),
(4,'MaRF','Findings of ACL 2026','在 ARQMath-3 上融合文本与公式表示。本次只用题面关系线索作为低成本近似，未训练公式双编码器。'),
(3,'Learned Relevance Priors','Findings of EMNLP 2026','研究检索器可能学到的标注偏好。本次逐组移除位置、时间和正误，检查是否依赖这些信息。'),
(5,'ReasonRank','ACL 2026','用合成推理数据和强化学习训练列表重排。当前正文引用监督只有 248 人，先检验轻量排序器，以控制数据量与计算开销。')]:
    q=p('');link(q,title,papers[i]['source']);q.add_run('　'+venue)
    q.paragraph_format.keep_with_next=True
    p(body)
h('可复核范围')
p('开发集已用于多轮探索。未访问封存集，未新增语义裁判调用。题号命中不能验证每次作答与数学迁移，旧版文字筛读也不能代替图片和独立教师复核。研究结果按开发集口径解释。')
sources([('论文全文与校验值','../card_rank_20261222_r1/exact01/papers.json'),('实验文件夹','.')])
target=Path(sys.argv[1]);assert not target.exists()
d.save(target)
