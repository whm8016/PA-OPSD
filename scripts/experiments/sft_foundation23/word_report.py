"""Append to a copy of the ongoing Word notebook. Validate and publish separately after rendering."""
from pathlib import Path
import json,sys,hashlib
from docx import Document
from docx.shared import Pt,Inches
from docx.oxml import OxmlElement as Elem
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

D=Path("outputs/pa_opsd/sft_foundation23_20261223_r1")
src=Path("docs/LongTutor_学情卡与历史检索实验记录.docx")
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text(encoding="utf8"))
def write(path,obj):
    with path.open("x",encoding="utf8") as f:json.dump(obj,f,ensure_ascii=False,indent=1)
def link(p,title,target):
    if not str(target).startswith("https://"):
        file=Path(target)
        assert file.exists(),target
        target=file.resolve().as_uri()
    h=Elem("w:hyperlink")
    h.set(qn("r:id"),p.part.relate_to(target,RT.HYPERLINK,is_external=True))
    r=Elem("w:r");pr=Elem("w:rPr");color=Elem("w:color")
    color.set(qn("w:val"),"245C7C");pr.append(color);r.append(pr)
    t=Elem("w:t");t.text=title;r.append(t);h.append(r);p._p.append(h)
def caption(t):return doc.add_heading(t,2)
def page(t):
    p=doc.add_heading(t,1)
    p.paragraph_format.page_break_before=True
def text(t,strong=False):
    p=doc.add_paragraph()
    if strong:p.add_run(t).bold=True
    else:p.add_run(t)
    return p
def links(*items):
    p=doc.add_paragraph()
    for j,(label,path) in enumerate(items):
        if j:p.add_run("    ")
        link(p,label,path)
    return p
def table(header,body,widths,nums=(),size=10.5):
    assert sum(widths)<=6.45 and len(header)==len(widths)
    t=doc.add_table(rows=0,cols=len(header));t.autofit=False
    for col,w in zip(t.columns,widths,strict=True):col.width=Inches(w)
    pr=t._tbl.tblPr;b=Elem("w:tblBorders")
    for pos in ("top","bottom","left","right","insideH","insideV"):
        item=Elem("w:"+pos)
        for k,v in [("val","single"),("sz","4"),("color","D8E0E6")]:item.set(qn("w:"+k),v)
        b.append(item)
    pr.append(b)
    for i,cells in enumerate([header,*body]):
        r=t.add_row();pr=r._tr.get_or_add_trPr();pr.append(Elem("w:cantSplit"))
        if i==0:pr.append(Elem("w:tblHeader"))
        for j,(c,value) in enumerate(zip(r.cells,cells,strict=True)):
            c.width=Inches(widths[j])
            if not i or not i%2:
                sh=Elem("w:shd");sh.set(qn("w:fill"),"DCE7F0" if not i else "F3F6F8");c._tc.get_or_add_tcPr().append(sh)
            q=c.paragraphs[0];q.paragraph_format.space_before=Pt(2.5);q.paragraph_format.space_after=Pt(2.5)
            if j in nums:q.alignment=2
            z=q.add_run(str(value));z.font.size=Pt(size);z.bold=not i
    return t
def fmt(n,d=3):return "—" if n is None else f"{n:.{d}f}"
def ci(x):return "["+", ".join(f"{n:+.3f}" for n in x)+"]"
def seq(vals):return " → ".join(fmt(v) for v in vals)
def run(wd,expected,config):
    global doc
    assert wd.is_dir() and not list(src.parent.glob("~$*学情卡*.docx"))
    assert sha(src)==expected
    with (wd/"base.docx").open("xb") as f:f.write(src.read_bytes())
    assert sha(wd/"base.docx")==expected
    doc=Document(wd/"base.docx")
    headings=[p.text for p in doc.paragraphs if p.style.name=="Heading 1"]
    assert headings[-1].startswith("二十五、")
    p=load(config)
    out={k:D/p[k] for k in ("analysis","curve","loss","evidence","recheck","reader","stability","train","package")}
    report=load(out["analysis"]/"summary.json")
    stats=report["runs"];cmp=report["pairs"]
    ev=load(out["evidence"]/"verified.json")["groups"]
    loss=load(out["loss"]/"verified.json")["results"]
    claims=load(out["recheck"]/"verified.json")
    obs=load(out["stability"]/"verified.json")["summary"]
    updates=load(out["train"]/"verified.json")["runs"]
    release=load(out["package"]/"verified.json")
    assert claims["valid"]==sum(x["graded"] for x in stats.values())
    assert len(stats)*140==load(out["reader"]/"verified.json")["answers"]
    assert all(x["n"]==140 and (x["graded"]==140 or k in ("mix01","v4cycle02e4")) for k,x in stats.items())
    assert sha(out["curve"]/"loss.png")==load(out["curve"]/"verified.json")["png"]
    if p["final"]:
        assert set(stats)=={"v4_old","v4_public","v4_oracle","a_old","a_public","a_oracle",
                    "v4cycle02e2","v4cycle02e3","v4cycle02e4","acycle01e2","acycle01e3","mix01"}
        assert {k for k in ev if stats[k]["graded"]==140}==set(obs)
        assert stats["mix01"]["graded"]==12 and stats["mix01"]["mean"][-1] is None
    def tag_for(t):return {"v4val01":"v4_public","aval01":"a_public"}.get(t,t)
    def loss_rows(arm):
        lines=[]
        for j,(name,u) in enumerate(loss[arm]["dev"]["snapshots"].items(),1):
            tag=tag_for(name)
            if tag=="mix01_initial":continue
            train=loss[arm]["train"]["snapshots"][name]
            sc=stats[tag]
            issues=ev[tag]["annotation"]
            lines.append(["换稿" if arm=="M" else f"第 {j} 轮",fmt(train["ce"]),fmt(u["ce"]),
                          fmt(sc["mean"][-1],4),fmt(obs.get(tag,{}).get("avg_question"),4),issues["E"],issues["U"]])
        return lines
    hdr=["权重","训练 CE","开发 CE","人均分","题均分","无据","待定"]
    widths=[.88,1,1,.97,.97,.74,.74]
    body=loss_rows("V4")
    page("二十六、固定学情卡后，SFT 该训几轮？")
    text(p["main"],True)
    text("2026 年 12 月 23 日。教学主线固定 teaching-v4 和 Qwen2.5-7B-Instruct。训练 420 人，每次累积 4 人，每轮更新 105 步。开发集独立首答 140 人，覆盖 92 道题。")
    fig=doc.add_paragraph();fig.alignment=1
    fig.paragraph_format.line_spacing=1;fig.paragraph_format.space_after=Pt(2);fig.paragraph_format.keep_with_next=True
    assert sha(out["curve"]/"loss_word.png")==load(out["curve"]/"verified.json")["word"]
    pic=fig.add_run().add_picture(str(out["curve"]/"loss_word.png"),width=Inches(6.38))
    pic._inline.docPr.set("descr","上图显示 V4 训练 420 人，下图显示旧 A 续训 128 人。浅线是逐步训练损失，深线是 8 步均值，右侧为固定权重复算。")
    c=links(("图 1　每步训练交叉熵",out["curve"]/"online.csv"),("固定权重下的训练和开发交叉熵",out["curve"]/"snapshot.csv"))
    c.paragraph_format.space_after=Pt(4)
    text("左图每一批人的题目难度不同。V4 第二轮的 105 批损失全部低于上一轮同一批，最后几步却往上走。只看末尾斜率容易误判。右图将每轮权重固定，在各自全量样本上复算，更适合看拟合趋势。")
    text("开发损失计算时给定参考回复的前文。实际教学要从头作答，还要分别检验数学步骤与历史事实。两条路线起点和监督稿不同，损失随轮次的变化各自解释。")
    page("二十七、420 人主线的首答质量")
    text(p["v4"],True)
    table(hdr,body,widths,range(1,7))
    text("人均分采用官方四维 Content，按 140 人平均。题均分先对同一道题的学生求平均，再对 92 题等权。无据指至少有一处历史断言缺证据或与卡片矛盾，待定单列。逐条核对由 Codex 完成，知道组别，属于教学排查。")
    caption("升分集中在哪些题")
    a=cmp["v4cycle02e4-v4_public"]
    text(f"第四轮比第一轮高 {a['effect'][-1]:.4f}，{a['wins']} 人升、{a['ties']} 人平、{a['losses']} 人降。按当前题整簇重采样 20,000 次，差值的 95% 区间为 {ci(a['ci'])}。历史利用下降 0.043，策略提高 0.300，连贯提高 0.307，易懂提高 0.236。")
    text("第 3816 题有 8 人。相对第一轮，第二轮从该题获得净增 20 分中的 16 分，第四轮获得 28 分中的 12 分。去掉该题，剩余 132 人分别提高 0.0303 和 0.1212。按 92 题等权，第四轮比第一轮高 0.1276，45 题上升、14 题持平、33 题下降。")
    caption("评分与事实核对要分开")
    text("开发集第 129 人的卡片写明第 2426 题答错。第四轮说“之前那道除以7、商15余6的题你做对了！”题目找对，正误说反。该回复历史单项仍获 4 分，四维均分从第一轮的 1.00 升至 4.50。")
    paired=load(out["evidence"]/"verified.json")["paired"]
    e,eu=(paired["v4cycle02e4-v4_public_"+t] for t in ("E","EU"))
    text(f"第四轮新增 {e['wins']} 人有无据或矛盾陈述，另有 {e['losses']} 人不再出现。占比净增 {e['effect'][0]*100:.1f} 个百分点，按题重采样的 95% 区间为 {e['ci'][0]*100:.1f} 至 {e['ci'][1]*100:.1f}。若把待定也计入，两轮相差 {eu['effect'][0]*100:.1f} 个百分点，区间为 {eu['ci'][0]*100:.1f} 至 {eu['ci'][1]*100:.1f}。")
    links(("逐人对照",out["reader"]/"index.html"),("题目贡献",out["stability"]/"questions.csv"),("历史核对",out["evidence"]/"history.csv"),("配对结果",out["analysis"]/"summary.json"))
    page("二十八、换用 128 份复核稿后会怎样？")
    text(p["explore"],True)
    text("旧 A 从 retain 版 SFT420 权重 4744f362 出发，使用固定的 128 人面板，每轮 32 步。V4 换稿组从 8618589c 出发，沿用新卡，用同一批人和同一批复核稿续训 32 步。所有人均来自 420 人训练池。")
    caption("旧 A 路线，逐轮比较相同示范")
    table(hdr,loss_rows("A"),widths,range(1,7))
    text("第 21、30、44 人在旧 A 输入中没有可引用旧题。首轮没有编造旧题。第二轮却断言三个孩子都做对过苹果方程，还复述解法。第三轮三人又变为相同的“苹果的个数×3+5=20”。回查各 199 条原始记录，分苹果题的条件和这些断言不符。")
    if "mix01" in stats:
        caption("V4 公开输入不变，另训 32 步")
        table(["条件","训练 CE","开发 CE","无据","待定","未结束"],[[name,
            fmt(loss["M"]["train"]["snapshots"][key]["ce"]),fmt(loss["M"]["dev"]["snapshots"][key]["ce"]),
            ev[tag]["annotation"]["E"],ev[tag]["annotation"]["U"],stats[tag]["no_eos"]]
             for name,tag,key in [("V4 首轮","v4_public","mix01_initial"),("V4 换稿","mix01","mix01")]],
             [1.28,1.04,1.04,.85,.85,1.12],range(1,6))
        text("这里的训练 CE 都在 128 份换稿上复算。网络中断后，换稿组仅 12/140 人有有效评分，按预算停止补评，不计算组均分。140 人均已核对原文。第 15 人只记录答错，回复却编出了具体选项 D。")
    text("128 份复核稿中有 118 份明确标注旧题，迁移到 V4 后均可见。两版 128 人训练输入都没有空卡。下次应保留“查不到就直接教当前题”的示范。")
    links(("示范迁移",D/"transfer01/review.jsonl"),("空卡原文",out["evidence"]/"acycle01e2.empty.jsonl"),("监督分布",D/"exposure01/verified.json"))
    page("二十九、金标诊断和回复截断各影响多少？")
    text("V4 首轮把外置预测全部换成金标并同步换策略，Content 仅增加 0.0125。放宽长度解决了这批截断，数学推导和旧题正误仍需另查。",True)
    caption("同一权重，分开改动生成上限和诊断")
    rows_=[]
    for k,title in [("v4","V4 首轮"),("a","旧 A 首轮")]:
        pub=stats[k+"_public"]
        old=stats[k+"_old"];ora=stats[k+"_oracle"]
        r=cmp[k+"_oracle-"+k+"_public"]
        rows_.append([title,fmt(old["mean"][-1],4),fmt(pub["mean"][-1],4),fmt(ora["mean"][-1],4),f"{r['effect'][-1]:+.4f}",ci(r["ci"])])
    table(["权重","原 192","原 384","金标 384","金标差","差值 95% 区间"],rows_,[1.02,.84,.84,.93,.88,1.83],range(1,6),10)
    text("V4 有 29 人的诊断和策略改变，12 人升、7 人平、10 人降。旧 A 改变 59 人，25 人升、9 人平、25 人降。两项字段一起改变，只能估计联合影响。金标原因和参考回复均未交给生成模型，金标条件不参与选型。")
    caption("诊断来自外置预测器")
    text("用完整的官方历史前缀和当前题计算特征。训练 420 人使用五折折外预测，开发时由全部训练池拟合的模型预测。SFT 只训练回复。外置模型的分类结果不会被正文损失直接更新。")
    table(["V4 真值与预测","概念","程序","回忆","迁移","召回"],[
        ["概念缺口",16,4,1,4,"16/25"],["程序错误",3,59,1,8,"59/71"],["回忆失败",0,0,30,0,"30/30"],["迁移不足",1,7,0,6,"6/14"]],
        [1.8,.86,.86,.86,.86,1.06],range(1,6))
    text("行是真值，列是预测。V4 命中 111/140，Macro-F1 为 0.7227。旧 A 命中 81/140，Macro-F1 为 0.5248。迁移类中 7 人被判成程序错误。诊断单项在本机核对，裁判调用为零。")
    caption("未结束回复按最后一个词元判定")
    text("两条路线首轮有 96/420 和 25/128 份训练目标超过 192 词元。训练保留完整正文和结束符。生成上限 192 时，V4 有 6 人、旧 A 有 23 人未出结束符。延长到 384 后，这 29 人原前缀逐词相同且均正常结束。")
    links(("诊断矩阵",D/"diag01/verified.json"),("V4 重放",D/"v4read01/verified.json"),("A 重放",D/"aread01/verified.json"))
    page("三十、训练实现和下一轮纠错监督")
    text("本轮只做正文监督。先检查训练实际更新，再从公开输入生成独立首答。未启用教师、KL、首词加权或强化学习。",True)
    caption("从训练文件追到权重")
    new=[v for k,v in updates.items() if k not in ["aval01","v4val01"]]
    text("基座使用 NF4 量化和 BF16 计算。LoRA 秩 8，缩放参数 16，七类投影。学习率 5×10⁻⁵，AdamW 不加权重衰减，梯度裁剪上限 1，种子 42。每轮从上一轮权重重新建立优化器，每次先对个人有效词元取平均，再对 4 人取平均。")
    text(f"最后一个提示位置预测第一个回复词元。新续训的 {len(new)} 组均先跑真实 4 人短批，丢弃短批权重后从原起点正式训练。各组首步指纹与短批一致。正确移位的分布距离至多 {max(x['shift_max'] for x in new):.4f}，错一位至少 {min(x['wrong_shift_min'] for x in new):.4f}。196 个有效投影均有变化，基座探针未变。")
    text("V4 第二轮首次运行在首步指纹不一致时中止。统一确定性计算和首批检查后重跑通过。没有将失败权重计入结果。")
    caption("怎样做首错纠正")
    text("此前 F 组第 15137 号学生的历史题答错，模型却说“你之前做对过”。旧方法保留开头 3 个词元，单独监督 21 个纠正词元，不在局部修正后附结束符。规则修复后在 128 人中只触发 2 人，覆盖太窄。")
    text("ICML 2026 的 SCoRe 先让学生尝试，教师纠正第一处关键错误，筛选成功续写用于监督，之后另做强化学习。项目可先在训练池核对旧题、正误和数学步骤，再检查纠正后的整段续写。开发错误只用于评估。")
    links(("SCoRe 论文","https://proceedings.mlr.press/v306/lyu26j.html"),("筛选源码","https://github.com/haruhi-sudo/SCoRe/blob/a244941ed2f202d2809458cbb0651995bce59a62/MPS/format/SCoRe_SFT_llamafactory_format_convert.py"),("OPSD 训练脚本","https://github.com/siyan-zhao/OPSD/blob/ae7d2519e94920c4eb6206c0c26de46d9c50abae/scripts/run_sft.sh"),("ACL 2026 损失研究","https://aclanthology.org/2026.acl-long.1393/"))
    caption("评测与已知边界")
    text(f"官方 Content 单项使用北邮 deepseek-v4-flash。有效评分 {claims['valid']:,}/{len(stats)*140:,}，含复用。共登记请求 {claims['total']} 次，含连接失败和 {claims['retries']} 次重试。开发集参与选型，封存集未用。第 391 行同题组有 26 人漏检七边形内角和旧题，卡片冻结后仍保留这项局限。")
    links(("首轮起点",out["package"]/(release["name"]+".zip")),("第四轮",D/"candidateV4/SFT420-V4-E4.zip"),("训练回执",out["train"]/"verified.json"),("评分原文复核",out["recheck"]/"verified.json"),("方法与源码",D/"方法与审阅.md"))
    if p.get("coverage"):
        linkdata=load(D/p["coverage"]/"verified.json")
        perf=linkdata["summary"]
        cases=load(D/p["outcome"]/"verified.json")["stats"]
        sig=load(D/p["signals"]/"verified.json")["summary"]
        names=["v4_public","v4cycle02e2","v4cycle02e3","v4cycle02e4","mix01"]
        assert all(linkdata["sources"][k]==ev[k]["review"] for k in names)
        page("三十一、旧题找到了，为什么还会说错？")
        text("与首轮相比，第四轮新增 23 人出现历史问题。其中 16 人的卡已找齐专家明示的旧题，2 人有漏检，另 5 人的专家回复没有明示题号。",True)
        caption("同一批 140 人，卡片和诊断均固定")
        grid=[]
        for j,k in enumerate(names,1):
            z=perf[k]
            row=[z[a]["count"].get("E",0) for a in ("已找齐","未找齐","未明示")]
            assert sum(row)==ev[k]["annotation"]["E"]
            grid.append([f"第 {j} 轮" if j<=4 else "首轮换稿",*row,sum(row),cases[k]["explicit"],cases[k]["praise"]])
        table(["模型","齐 98","缺 14","无 28","合计","称答对","表扬"],grid,[1.12,.82,.82,.82,.80,1.03,.86],range(1,7),10)
        text("前三列按原专家题号是否全部出现分组，依次为找齐、未找齐、专家未明示。格内是有历史问题的人数。末两列为其中能定位到错题，却称答对或对当次表现作肯定评价的例子。混合多题、无法唯一定位的情况另查。")
        caption("示范里怎样描述旧题正误")
        rows_signal=[]
        for label,key,part in [("主线 420","V4","all"),("同人 128","V4","matched"),("换稿 128","M","matched")]:
            z=sig[key][part]
            rows_signal.append([label,z["can_reference_wrong"],z["marked_wrong_reference"],
                     z["signals"]["positive"]["n"],z["signals"]["negative"]["n"]])
        table(["训练目标","卡有错题","标注引错题","提做对","提做错"],rows_signal,[1.38,1.23,1.36,1.08,1.08],range(1,5))
        text("按“答对了”“做对过”“答错”“没做对”等固定措辞统计人数，排除了鼓励语和指当前题的用法。没有这类措辞也可能提到旧题。不同写法可能漏计。")
        text("称呼也有类似倾向。420 份示范中 397 份以“小同学”开头，四轮纯 SFT 每轮都是 140/140。换稿续训后为 0/140。未用蒸馏教师也会出现这种固定开场，不能只归因于教师。")
        text("换稿后未再查到把错题说成做对的同类明确例子，仍有 20 人出现其他问题。第 21 和 116 人没有可引用旧题，却分别被写出解方程和读天气图的经历。后续先补错题、空卡及同题多次作答的示范，固定步数验证。")
        links(("专家题核对",D/p["coverage"]/"dev.csv"),("词元位置",D/p["signals"]/"positions.csv"),
              ("错答核对",D/p["outcome"]/"contradictions.csv"),("逐题原文",out["reader"]/"index.html"))
    assert len([x for x in doc.paragraphs if x.style.name=="Heading 1"])==len(headings)+5+int(bool(p.get("coverage")))
    assert sha(src)==expected
    doc.save(wd/"candidate.docx")
    write(wd/"export.json",dict(before=expected,candidate=sha(wd/"candidate.docx"),input=p,script=sha(Path(__file__))))
if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
