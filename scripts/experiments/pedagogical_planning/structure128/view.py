"""Auditable local side by side view with anonymous row numbers. No network requests."""

import sys, shutil, html
from .build import ROOT, ARCH, DK, LAST, rows, load
from .score import unique


def esc(v):
    return html.escape(str(v))


def show(out):
    ids = load(ROOT / "data02/panel.json")["dev"]
    cases = unique(ARCH / "inputs.jsonl")
    gold = unique(ARCH / "gold.jsonl")
    model = unique(ROOT / "official01/result/pred.jsonl")
    base = unique(ARCH / "base.jsonl")
    old = unique(DK / "official.metrics.jsonl")
    new = unique(ROOT / "judge01/official.metrics.jsonl")
    meta = {v["id"]: v for v in rows(LAST / "local_only.jsonl")}
    blocks = []
    for k in ids:
        r = meta[k]
        g = gold[k]
        b = base[k]
        v = model[k]
        c = cases[k]
        flags = []
        if g["diagnosis"] == "Transfer Deficit":
            flags.append("迁移不足")
        if not v["diagnosis"]:
            flags.append("空输出")
        if new[k]["diagnosis_correct"] != old[k]["diagnosis_correct"]:
            flags.append("改对" if new[k]["diagnosis_correct"] else "改错")
        for j, s in enumerate(["信息提取", "跨次推理", "防幻觉"]):
            if new[k]["memory_correct"][j] != old[k]["memory_correct"][j]:
                flags.append(s + "变化")
        detail = "<p>" + esc(c["question_info"]) + "</p>"
        for j, item in enumerate(g["memory"]):
            detail += (
                "<h4>Q"
                + str(j + 1)
                + "　"
                + esc(item["query"])
                + '</h4><div class="cols">'
            )
            for title, a, w in [
                ("金标", g, None),
                ("基座", b, old[k]),
                ("训练后", v, new[k]),
            ]:
                z = a["memory"][j]["answer"] if j < len(a["memory"]) else ""
                mark = "" if w is None else (" ✓" if w["memory_correct"][j] else " ×")
                detail += (
                    "<section><b>"
                    + title
                    + mark
                    + "</b><p>"
                    + esc(z or "空")
                    + "</p></section>"
                )
            detail += "</div>"
        detail += '<h4>诊断、理由及教学原文</h4><div class="cols">'
        for title, a in [("金标", g), ("基座", b), ("训练后", v)]:
            detail += (
                "<section><b>"
                + title
                + "　"
                + esc(a["diagnosis"] or "空")
                + "</b><p>"
                + esc(a["reason"] if a["diagnosis"] else "原版解析未通过")
                + "</p><p>"
                + esc(a["content"])
                + "</p></section>"
            )
        detail += (
            "</div><details><summary>查看原版 199 条历史</summary><p>"
            + esc("\n\n".join(c["history_info"]))
            + "</p></details>"
        )
        blocks.append(
            f'<details class="row" data-flags="{esc(" ".join(flags))}" data-q="{r["q"]}" id="r{r["i"]}"><summary>索引 {r["i"]}　题 {r["q"]}　金标 {esc(g["diagnosis"])}　｜　{esc(b["diagnosis"] or "空")} → {esc(v["diagnosis"] or "空")}　{" ".join(flags)}</summary>{detail}</details>'
        )
    assert len(blocks) == 140
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>LongTutor 140 人逐题核对</title>
<style>body{margin:auto;max-width:1300px;padding:3vw;font:16px/1.6 system-ui;background:#f4f7f8;color:#10293b}header{position:sticky;top:0;background:#f4f7f8;padding:12px 0}summary,button{cursor:pointer}input,select,button{padding:9px;border:1px solid #a7c2c3;background:white;border-radius:5px;margin:3px}.row{background:white;padding:14px;margin:8px 0;border-left:4px solid #13726e}p{white-space:pre-wrap;overflow-wrap:anywhere}.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}section{padding:12px;background:#edf3f9}section:last-child{background:#e5f5ed}b{color:#24546f}@media(max-width:750px){.cols{grid-template-columns:1fr}}</style>
<h1>LongTutor · 同题核对</h1><p>Qwen2.5-7B-Instruct　128 人训练，140 人开发。诊断从基座到训练后。✓ 和 × 对应官方逐问计分，含传输失败按原版计分。索引从零开始。仅在本地查看，请勿公开学生记录。</p>
<header><select id="filter"><option value="">全部</option><option>迁移不足</option><option>改对</option><option>改错</option><option>空输出</option><option>信息提取变化</option><option>跨次推理变化</option><option>防幻觉变化</option></select><input id="query" placeholder="按当前题号筛选"><button id="demo">看 4138 → 4139</button>　<span id="count"></span></header>"""
    page += (
        "".join(blocks)
        + """<script>
const f=document.querySelector('#filter'),q=document.querySelector('#query'),rows=Array.from(document.querySelectorAll('.row'));
function refresh(){let n=0;for(let r of rows){r.hidden=!r.dataset.flags.includes(f.value)||(q.value.trim()!==''&&r.dataset.q!==q.value.trim());if(!r.hidden)n++}document.querySelector('#count').textContent=n+' / 140 人'}
f.onchange=refresh;q.oninput=refresh;document.querySelector('#demo').onclick=()=>{q.value='4139';f.value='迁移不足';refresh();const d=document.querySelector('#r671');d.open=true;d.scrollIntoView({block:'center'})};refresh()</script></html>"""
    )
    with (out / "逐题对照.html").open("x", encoding="utf8") as f:
        f.write(page)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    show(out)
