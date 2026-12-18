"""Trace each suggestion to its training action and the student's visible evidence."""

import sys
from html import escape
from pathlib import Path

from .metric import load, read, sha, task
from .policy import ACTIONS, qid


def run(root, out):
    assert __debug__
    out.mkdir()
    before = read(root / "input02/public.jsonl")
    after = read(root / "write04/responses.jsonl")
    assert (
        sha(root / "write04/responses.jsonl")
        == load(root / "review02/summary.json")["binding"]["output"]
    )
    math = {r["i"]: r for r in read(root / "review02/math.jsonl")}
    source = {
        x["qid"]: x["record"] for x in load(root / "fit02/model.json")["examples"]
    }
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>从旧题到下一步</title>
<style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#132f42;margin:40px auto;max-width:1080px;background:#f5f6f5;padding:0 3vw}h1{margin:0}small,b{color:#006258}details{margin:9px 0;background:white}summary{cursor:pointer;padding:12px 16px}summary:hover{background:#e2ece9}div{display:grid;grid-template-columns:1fr 1fr}article{padding:0 20px}pre{line-height:1.8;font:inherit;white-space:pre-wrap;overflow-wrap:anywhere}section{margin:8px 20px;padding:12px;background:#fff5e4}header{margin:16px 0}label{padding:5px 9px;display:inline-block;cursor:pointer}input:checked+label{background:#14475a;color:white}#changed:checked~main .row:not(.changed),#original:checked~main .row:not(.original),#math:checked~main .row:not(.math),#err:checked~main .row:not(.err){display:none}@media(max-width:760px){div{display:block}body{font-size:14px}}</style>
<body><small>LongTutor　/　开发集 140 人　/　2026.12.16</small>
<h1>从旧题到下一步</h1><header>49 人采用教学动作，91 人沿用旧稿。展开可核对当前题、引用依据、检索范例及两份回复。训练题只用于选择动作。数学复核只检查当前题的明确矛盾，未独立盲审。页面不含语义评分。</header>"""
    for k, name in [
        ("all", "全部 140"),
        ("changed", "改写 49"),
        ("original", "保留 91"),
        ("math", "数学复核 36"),
        ("err", "旧稿有明确错误 10"),
    ]:
        html += f"<input type=radio id={k} name=f {'checked' if k == 'all' else ''}><label for={k}>{name}</label>"
    html += "<main>"
    reason = {
        "same_stem": "同题干，保留",
        "no_action": "动作未通过检查",
        "no_link": "无匹配答对题",
        "transfer": "已改写",
    }
    for i, (a, b) in enumerate(zip(before, after, strict=True), 1):
        assert a["id"] == b["id"]
        head, card, strategy = task(a["public"])
        t = b["trace"]
        changed = t["reason"] == "transfer"
        css = "changed" if changed else "original"
        if i in math:
            css += " math" + (" err" if math[i]["old"] == "error" else "")
        topic = ACTIONS[t["action"]][2] if changed else ""
        html += f'<details class="row {css}"><summary>第 {i:03} 人　题 {qid(head)}　<b>{reason[t["reason"]]}</b>　{topic}　{strategy}</summary>'
        used = next((r for r in card if qid(r) == t.get("link")), None)
        html += f"<div><article><b>当前题</b><pre>{escape(head)}</pre></article><article><b>{'选中的答对题' if changed else '可引用记录'}</b><pre>{escape(used or chr(10).join(card) or '空卡')}</pre></article></div>"
        html += f"<div><article><b>联合 42 原文</b><pre>{escape(a['base'])}</pre></article><article><b>{'新稿' if changed else '保留原稿'}</b><pre>{escape(b['content'])}</pre></article></div>"
        if i in math:
            v = math[i]
            tag = {
                "error": "明确错误",
                "unclear": "有疑义",
                "not_identified": "未发现明确矛盾",
            }
            html += f"<section>旧稿{tag[v['old']]}，新稿{tag[v['new']]}。{escape(v['note'])}<br>{escape(v['check'])}<br>{escape(v['review'])}</section>"
        html += f"<details><summary>训练题 {t['source']}　动作匹配分 {t['p']:.3f}</summary><article><pre>{escape(source[t['source']].split('时间: ')[0])}</pre></article></details></details>"
    (out / "从旧题到下一步.html").write_text(html + "</main></body></html>", "utf8")
    assert (
        html.count('class="row ') == 140
        and html.count('class="row changed') == 49
        and html.count("<section>") == 36
    )
    print("checked", len(before))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
