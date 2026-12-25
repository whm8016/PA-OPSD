"""Write the verified results into the existing PPT and the single project route report."""
import argparse
import copy
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

from .prepare import RUN, read, sha, write

PPT = Path("docs/LongTutor_OPSD_阶段汇报_20261221.pptx")
NAV = Path("docs/代码阅读与工作区规范.md")
LAB = Path("docs/实验留痕.md")


def current_route():
    source = NAV.read_text(encoding="utf8")
    matches = re.findall(r"当前写入入口为\[研究路线报告 V9\]\(([^\n)]+)\)",source)
    assert len(matches)==1
    return Path(matches[0])


def format_score(value):
    return f"{value:.3f}"


def signed(value):
    return format(Decimal(str(value)).quantize(Decimal("0.001"),rounding=ROUND_HALF_UP),"+.3f").replace("-","−")


def range_text(bounds, formatter=signed):
    a,b=map(formatter,bounds)
    return a if a==b else f"{a} 至 {b}"


def describe(data):
    n,valid=data["n"],data["valid"]
    complete=valid==n
    score=range_text(data["equal_full_mean_range"],format_score)
    draft = f"有效 {valid}/{n}，教学分 {score}"
    if not complete and valid:
        draft += f"，有效评分均值 {data['equal_mean']:.3f}"
    diffs = {arm:range_text(d["full_mean_range"]) for arm,d in data["pairs"].items()}
    intervals = {arm:range_text(d["ci"]) for arm,d in data["pairs"].items()}
    return score, draft, diffs, intervals


def report_text(data):
    score,draft,diffs,intervals=describe(data)
    verified=data["verified"]
    overview = (
        "2026-12-21。从第一轮 SFT420 出发，等权组和历史加权组共用 420 人训练样本、"
        "原标注示范、冻结 SFT420 教师与备课、种子 42、批量 4、学习率 5e-5、105 步优化和 192 词元预算。"
        "CE 与正向 KL 各占一半。新组全部有效回复词元的 KL 权重为 1。"
    )
    eval_text=(
        "三组在同一开发集 140 人、92 题上逐人配对。模型只读公开的题目、学情卡、预测诊断与策略。"
        "LongTutor 原版 Content，北邮 DeepSeek V4 Flash，历史两组复用原分。"
        "95% 区间按题号整簇重抽 20,000 次，种子 42。缺分按 1 至 5 得全分母界限。"
    )
    comparison=(
        f"等权减三倍为 {diffs['joint42']}，95% 区间 {intervals['joint42']}。"
        f"等权减同预算 SFT 为 {diffs['sft42']}，95% 区间 {intervals['sft42']}。"
    )
    limitation="结果来自种子 42 和已用于历史选型的开发集。封存集未启用，训练随机性与真实学习增益仍待检验。"
    audit=(
        f"Codex 自审。正式组实跑 {verified['updates']} 步，监测到 {verified['changed_modules']} 个 LoRA 模块更新，"
        f"相对起点参数 L2 差 {verified['adapter_l2']:.3f}，每步检查教师锚点输出保持一致。"
        f"示范 CE 覆盖 {verified['ce_positions']:,} 个正文或结束位置，"
        f"正向 KL 覆盖学生自写回复 {verified['kl_positions']:,} 个位置。"
        "外置诊断与策略无直接训练损失，诊断离线复核用 0 次裁判请求。"
        f"Content 实际调用 {data['requests']} 次，含重试 {data['retries']} 次。"
    )
    return overview,eval_text,comparison,limitation,audit


def write_report(summary, folder):
    score,draft,_,_=describe(summary)
    overview,eval_text,comparison,limitation,audit=report_text(summary)
    (folder/"结果.md").write_text(
        "# 第二轮 420 人 KL 位置等权对照\n\n"
        f"{overview}\n\n{eval_text}\n\n"
        "| 第二轮方案 | 教学分 | 评分覆盖 |\n|---|---:|---:|\n"
        "| 继续纯 SFT | 2.979 | 140/140 |\n"
        "| SFT＋EPI-OPSD，前 8 个词元三倍 | 3.191 | 140/140 |\n"
        f"| SFT＋EPI-OPSD，KL 位置等权 | {score} | {summary['valid']}/140 |\n\n"
        f"{comparison}\n\n"
        "本次配对中，等权组分数低于开头三倍组，且相对同预算纯 SFT 的区间跨零。\n\n"
        f"{limitation}\n\n## 训练与评分审阅\n\n{audit}\n\n"
        "[冻结计划](plan.json) · [两处代码差异](training.diff) · [真实短批](smoke01/verified.json) · "
        f"[正式训练]({summary['stage']}/verified.json) · [逐题配对](scores_final/paired.jsonl) · [评分摘要](scores_final/summary.json)\n",
        encoding="utf8",
    )


def deck_candidate(source, destination, data):
    from pptx import Presentation
    from pptx.oxml.xmlchemy import qn
    from pptx.util import Inches

    deck=Presentation(source)
    slide=deck.slides[5]
    title=next(s for s in slide.shapes if s.name=="Title")
    assert "3.191" in title.text and "第二轮" in title.text
    table_shape=next(s for s in slide.shapes if s.has_table)
    table=table_shape.table
    assert len(table.rows)==5 and table.cell(4,2).text=="3.191"
    _,draft,diffs,intervals=describe(data)
    score=range_text(data["equal_full_mean_range"],format_score)

    def replace(frame, content):
        p=frame.paragraphs[0]
        assert len(frame.paragraphs)==1
        p.runs[0].text=content
        for node in list(p._p):
            if node.tag==qn("a:br"):
                p._p.remove(node)
        for run in p.runs[1:]:
            run.text=""
        return p

    replace(title.text_frame, "第二轮 420 人联合训练的位置等权对照")
    replace(table.cell(4,1).text_frame,"SFT＋EPI-OPSD，前 8 个词元三倍")
    table._tbl.append(copy.deepcopy(table.rows[4]._tr))
    replace(table.cell(5,1).text_frame,"SFT＋EPI-OPSD，所有有效词元等权")
    replace(table.cell(5,2).text_frame,score)
    for row in table.rows:
        row.height=Inches(.55)
    p=replace(next(s for s in slide.shapes if s.name=="Interpretation").text_frame,
              f"等权减三倍组 {diffs['joint42']}，95% 区间 {intervals['joint42']}。")
    p.add_line_break()
    run=p.add_run()
    run._r.replace(run._r.get_or_add_rPr(),copy.deepcopy(p.runs[0]._r.get_or_add_rPr()))
    run.text=f"等权减同预算纯 SFT {diffs['sft42']}，95% 区间 {intervals['sft42']}。"
    replace(next(s for s in slide.shapes if s.name=="Source").text_frame,
            f"LongTutor 同一开发集 140 人。等权组评分有效 {data['valid']} / 140。分差按未舍入值计算。三种子历史结果见第 11 页。")
    for line in (*report_text(data),draft,f"运行记录 {RUN.as_posix()}/结果.md。"):
        slide.notes_slide.notes_text_frame.add_paragraph().text=line

    stage=deck.slides[17]
    boxes=[s for s in stage.shapes if s.has_text_frame and s.text.startswith("第一轮 SFT 得")]
    if len(boxes)==1:
        replace(boxes[0].text_frame,f"同预算续训 105 步。等权 {score}，开头三倍 3.191，纯 SFT 2.979。")
    deck.save(destination)
    saved=Presentation(destination)
    assert len(saved.slides)==len(deck.slides)
    assert any(s.has_table and s.table.cell(5,2).text==score for s in saved.slides[5].shapes)


def route_candidate(source, destination, data):
    from docx import Document
    from docx.oxml import OxmlElement

    doc=Document(source)
    markers=[p for p in doc.paragraphs if p.text.startswith("1.13 续")]
    assert markers
    last=markers[-1]
    anchor=last._p.getnext()
    while anchor is not None:
        text="".join(n.text for n in anchor.xpath(".//w:t") if n.text)
        if text.startswith(("2026-12-","运行记录")):
            break
        anchor=anchor.getnext()
    assert anchor is not None
    heading=doc.add_heading("1.13 续　第二轮 420 人的位置等权对照",3)
    heading.paragraph_format.page_break_before=True
    blocks=[heading._p]
    overview,eval_text,comparison,limitation,audit=report_text(data)
    for text in (overview,eval_text):
        blocks.append(doc.add_paragraph(text)._p)
    table=doc.add_table(rows=0,cols=3)
    table.style="Table Grid"
    score,*_=describe(data)
    for row in (
        ("第二轮训练方案","Content 四维均分","有效评分"),
        ("继续纯 SFT","2.979","140 / 140"),
        ("联合训练，前 8 个词元三倍","3.191","140 / 140"),
        ("联合训练，所有有效词元等权",score,f"{data['valid']} / 140"),
    ):
        for cell,item in zip(table.add_row().cells,row,strict=True):
            cell.text=item
    blocks.append(table._tbl)
    for text in (comparison,audit,limitation,f"2026-12-21，{RUN.as_posix()}/结果.md，逐人配对见 scores_final/paired.jsonl。"):
        blocks.append(doc.add_paragraph(text)._p)
    for el in blocks:
        anchor.addnext(el)
        anchor=el
    doc.save(destination)
    before,after=Document(source),Document(destination)
    assert len(after.tables)==len(before.tables)+1
    assert sum("1.13 续　第二轮 420 人的位置等权对照"==p.text for p in after.paragraphs)==1


def candidates(folder):
    folder.mkdir()
    data=read(RUN/"scores_final/summary.json")
    write_report(data,RUN)
    route=current_route()
    stamp=dict(ppt=sha(PPT),route=sha(route),route_path=str(route),summary=sha(RUN/"scores_final/summary.json"))
    deck_candidate(PPT,folder/"ready.pptx",data)
    route_candidate(route,folder/"ready.docx",data)
    for f in (folder/"ready.pptx",folder/"ready.docx"):
        with ZipFile(f) as archive:
            assert archive.testzip() is None
    write(folder/"prepared.json",stamp)


def replace_if_current(source, candidate, expected):
    if any(p.name.endswith(source.name[2:]) for p in source.parent.glob("~$*")):
        raise RuntimeError(f"文件正在编辑 {source}")
    assert sha(source)==expected, f"自生成候选以来原件已有改动 {source}"
    stamped_hash=sha(candidate)
    staged=source.with_name(".equal420_validated_" + source.name)
    with staged.open("xb") as stream:
        stream.write(candidate.read_bytes())
    assert sha(staged)==stamped_hash and sha(source)==expected
    os.replace(staged,source)
    assert sha(source)==stamped_hash
    return stamped_hash


def publish_route(folder):
    import pymupdf
    stamp=read(folder/"prepared.json")
    route=Path(stamp["route_path"])
    data=read(RUN/"scores_final/summary.json")
    assert stamp["summary"]==sha(RUN/"scores_final/summary.json")
    receipt=folder/"route_published.json"
    if receipt.exists():
        return read(receipt)["sha"]
    with pymupdf.open(folder/"route-review.pdf") as inspection:
        assert len(inspection)==1
        words=inspection[0].get_text()
        score=describe(data)[0]
        assert all(key in words for key in (score, "2.979", "3.191", "scores_final/paired.jsonl"))
    h=replace_if_current(route,folder/"ready.docx",stamp["route"])
    write(receipt,dict(file=str(route),sha=h))
    return h


def publish(folder):
    stamp=read(folder/"prepared.json")
    data=read(RUN/"scores_final/summary.json")
    assert stamp["summary"]==sha(RUN/"scores_final/summary.json")
    checks=read(folder/"visual/check.json")
    from pptx import Presentation
    assert checks["slideCount"]==len(Presentation(folder/"ready.pptx").slides)==len(Presentation(PPT).slides)
    assert not checks["textOverflow"]
    doc_sha=publish_route(folder)
    ppt_sha=replace_if_current(PPT,folder/"ready.pptx",stamp["ppt"])
    write(folder/"published.json",dict(pptx=ppt_sha,docx=doc_sha))
    entry = (
        "## 2026-12-21　第二轮 420 人 KL 位置等权基准\n\n"
        f"从第一轮 SFT420 出发，同一批 420 人、105 步、种子 42。开发集 140 人，"
        f"等权组 {describe(data)[0]}，三倍组 3.191，纯 SFT 2.979。"
        f"新评分 {data['requests']} 次，未启封。"
        "见[结果和审阅](../outputs/pa_opsd/equal420_20261221_r1/结果.md)、"
        "[冻结计划](../outputs/pa_opsd/equal420_20261221_r1/plan.json)、"
        "[阶段汇报第 6 页](LongTutor_OPSD_阶段汇报_20261221.pptx)。\n\n"
    )
    s=LAB.read_text(encoding="utf-8-sig")
    assert s.startswith("# 实验留痕\n\n")
    pending = "## 2026-12-21　第二轮 420 人 KL 位置等权基准"
    if pending in s:
        start = s.index(pending)
        stop = s.index("\n## ",start)
        s = s[:start]+entry+s[stop+1:]
    else:
        s = s.replace("# 实验留痕\n\n","# 实验留痕\n\n"+entry,1)
    LAB.write_text(s,encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","publish","publish_route"))
    parser.add_argument("folder",type=Path)
    a=parser.parse_args()
    {"prepare":candidates,"publish":publish,"publish_route":publish_route}[a.mode](a.folder)
