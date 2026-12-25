"""Prepare and verify a single table in the existing route report. No slide writes."""
from zipfile import ZipFile
from docx import Document
from docx.shared import Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from . import R, read, dump, sha
from ..equal420.deliver import current_route, replace_if_current, signed
import sys

TITLE = "1.13 续　核验备课能否改善教学首答"
NAMES = ["A 纯 SFT", "B 公开教师，在线", "C 核验备课，在线", "D 核验备课，固定"]


def validate(src, dst, expected):
    def blocks(f):
        with ZipFile(f) as z:
            assert z.testzip() is None
        d = Document(f)
        seq = ["".join(x.text or "" for x in t.xpath(".//w:t")) for t in d._element.body]
        return d, seq
    d, v = blocks(src)
    after, out = blocks(dst)
    assert out.count(TITLE) == 1 and len(after.tables) == len(d.tables) + 1
    n = out.index(TITLE)
    assert v == out[:n] + out[n+len(expected):] and out[n:n+len(expected)] == expected
    return dict(tables_before=len(d.tables), tables_after=len(after.tables), added_at=n)


def prepare(dir_, finding):
    src = current_route()
    stamp = sha(src)
    assert src.is_file() and not any(f.name.endswith(src.name[2:]) for f in src.parent.glob("~$*"))
    s = read(R/"grade01/summary.json")
    check = read(R/"review01/audit.json")
    assert sha(R/"grade01/summary.json") == check["score_sha"] and check["n"]==560
    doc = Document(src)
    assert not any(p.text == TITLE for p in doc.paragraphs)
    anchor, = [p._p for p in doc.paragraphs if p.text.startswith("2026-12-21，outputs/pa_opsd/equal420_")]
    heading = doc.add_heading(TITLE,3)
    heading.paragraph_format.page_break_before = True
    added = [heading._p]
    def para(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.14
        p.add_run(text).font.size = Pt(10.5)
        added.append(p._p)
    para("2026-12-21 至 22 日。冻结第一轮 SFT420，在 128 人、57 题的 368 处相同前文只换教师首选词，其余由原学生续写。核验备课与公开输入有 291 处分支相同。北邮 DK 判改对 15、改坏 11、未决 1，独立模型判 8、11、16。核验对旧备课，DK 判改对 12、改坏 17。未见稳定的局部净收益。")
    para("四组均从同一 Qwen2.5-7B-Instruct 第一轮 SFT420 出发，使用相同 128 份核验示范。A 仅示范 CE。B 至 D 示范 CE 和冻结教师正向 KL 各半，所有有效位置权重为 1。B、C 由当前学生采样，D 由初始模型采样。种子 42，批量 4，学习率 5e−5，32 步，采样及首答各限 192 词元。")
    para("开发集 140 人、92 题，模型仅凭公开输入贪心作答。原版 LongTutor Content 四项平均，北邮 deepseek-v4-flash。相对 A 的分差按人配对，95% 区间按题重抽 20,000 次。")
    table = doc.add_table(rows=0,cols=4)
    table.style = "Table Grid"
    table.autofit = False
    w = doc.sections[0]
    widths = [int((w.page_width-w.left_margin-w.right_margin)*f) for f in (.34,.15,.16,.35)]
    for col, width in zip(table.columns, widths):
        col.width = width
    values = [("续训方法","均分","有效数","相对 A 的 95% 区间")]
    for a, name in zip("ABCD",NAMES):
        score = s["arms"][a]
        diff = s["pairs"].get(a+"A")
        interval = "参照" if not diff else " 至 ".join(map(signed,diff["ci"]))
        values.append((name,format(score["observed"],".3f"),str(score["valid"])+"/140",interval))
    for i, data in enumerate(values):
        row = table.add_row()
        for j, (cell, item) in enumerate(zip(row.cells, data)):
            cell.width = widths[j]
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(3)
            p.alignment = 0 if not j else 1
            run = p.add_run(item)
            run.bold = not i
            run.font.size = Pt(9.5)
            if not i:
                bg=OxmlElement("w:shd")
                bg.set(qn("w:fill"),"E4EFF7")
                cell._tc.get_or_add_tcPr().append(bg)
    added.append(table._tbl)
    def delta(pair):
        v = s["pairs"][pair]
        return signed(v["observed"])+"（"+" 至 ".join(map(signed,v["ci"]))+"）"
    para(f"C 减 A 为 {delta('CA')}，C 减 B 为 {delta('CB')}，C 减 D 为 {delta('CD')}。{finding}")
    para("模型匿名复核将 A、B、C、D 中 19、59、76、70 人标为有无据历史说法。核验示范中没有“小同学，刚才”这一开头，C 有 110 人使用。问题可能涉及第一轮教师沿用旧话术。此项属事后排查，每人仅一位模型复核，无法证明因果。")
    para("Codex 核实四组各 20,067 个示范目标，联合组分别有 19,942、18,779、19,492 个 KL 位置。196 个 LoRA 模块更新，教师未变。外置诊断未参与训练，离线 Macro-F1 为 0.7227。单种子、分批评分、反复使用开发集限制了外推。封存集未用。")
    para(f"2026-12-22，{R.as_posix()}/结果.md。逐人评分见 grade01/paired.jsonl。")
    expected = []
    for node in added:
        expected.append("".join(x.text or "" for x in node.xpath(".//w:t")))
        anchor.addnext(node)
        anchor=node
    dir_.mkdir()
    temp=dir_/"ready.docx"
    doc.save(temp)
    checks=validate(src,temp,expected)
    assert sha(src)==stamp
    dump(dir_/"prepared.json",dict(path=str(src),source=stamp,sha=sha(temp),checks=checks,expected=expected))
    print(checks)


def publish(dir_):
    src=current_route()
    t=read(dir_/"prepared.json")
    temp=dir_/"ready.docx"
    assert str(src)==t["path"] and sha(temp)==t["sha"] and sha(src)==t["source"]
    assert validate(src,temp,t["expected"]) == t["checks"]
    result=replace_if_current(src,temp,t["source"])
    assert sha(src)==result and sum(p.text==TITLE for p in Document(src).paragraphs)==1
    dump(dir_/"published.json",dict(path=str(src),sha=result))
    print(src,result)


if __name__ == "__main__":
    {"prepare":prepare, "publish":publish}[sys.argv[1]](R/sys.argv[2], *sys.argv[3:])
