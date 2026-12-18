"""Self-contained, script-free inspection page. Omit student identifiers."""

import sys
from html import escape
from pathlib import Path

from ..harness.cross_scores import KEYS
from .features import task
from .pack import NAMES, load, read, sha

LABEL = ["联合 42", "继续 SFT 42", "联合 314", "继续 SFT 314", "修订示范", "换序修订"]


def run(root, out):
    assert __debug__
    out.mkdir()
    rows = read(root / "audit02/audit.jsonl")
    scores = read(root / "stats02/paired.jsonl")
    public = read(root / "pack01/public.jsonl")
    choices = read(root / "freeze01/choices.jsonl")
    replay = read(root / "replay01/choices.jsonl")
    assert (
        sha(root / "freeze01/choices.jsonl")
        == load(root / "stats02/summary.json")["lock"]["choices"]
    )
    assert len(rows) == 140
    body = []
    for x, s, p, v, r in zip(rows, scores, public, choices, replay, strict=True):
        assert x["id"] == s["id"] == p["id"] == v["id"] == r["id"]
        assert r["content"] == v["content"] and r["items"] == v["items"]
        assert all(v["selection"][k] == i for k, i in r["selection"].items())
        head, card, strategy = task(p["public"])
        z = v["selection"]["main"]
        assert s["source"]["main"] == NAMES[z]
        a = x["rec"]["uniform"]
        b = x["rec"][NAMES[z]]
        delta = None if None in (a["mean"], b["mean"]) else b["mean"] - a["mean"]
        flags = []
        if delta is None:
            flags.append("missing")
        elif delta < 0:
            flags.append("loss")
        elif delta > 0:
            flags.append("win")
        if b["backed"] and not a["backed"]:
            flags.append("gain")
        if any(row["never"] for row in x["rec"].values()):
            flags.append("unknown")
        if any(m["x"]["false_eq"] for m in v["items"]):
            flags.append("math")

        def answer(j, x=x, z=z, v=v, s=s, p=p):
            name = NAMES[j]
            record = x["rec"][name]
            note = ["旧回复"] if j == 0 else []
            if j == z:
                note.append("已选")
            if record["backed"]:
                note.append("只引答对题")
            if record["wrong"]:
                note.append("涉及仅错题")
            if record["off"]:
                note.append("卡外")
            if record["never"]:
                note.append("历史查无编号")
            elif record["missing"]:
                note.append("无在先记录")
            if v["items"][j]["x"]["false_eq"]:
                note.append("等式矛盾")
            t = s["scores"][name]
            sub = (
                "原评分缺失"
                if not t
                else " · ".join(str(t[k]) for k in KEYS[:4])
                + f"　均分 {record['mean']:.2f}"
            )
            return f"<article><strong>{LABEL[j]}</strong>　<em>{' / '.join(note)}</em><h4>{sub}</h4><pre>{escape(p['texts'][j])}</pre></article>"

        value = "缺分" if delta is None else f"{delta:+.2f}"
        top = answer(0) + (answer(z) if z else "<article>沿用旧回复</article>")
        rest = "".join(answer(j) for j in range(1, 6) if j != z)
        ctx = escape(
            head + "\n" + strategy + "\n\n" + "\n\n".join(card or ["无可引用记录"])
        )
        info = "　含历史查无编号" if "unknown" in flags else ""
        body.append(
            f'<details class="row {" ".join(flags)}"><summary>第 {x["i"]:03} 人　题 {x["qid"]}　{LABEL[z]}　<b>{value}</b>{info}</summary><pre class="card">{ctx}</pre><div>{top}</div><details><summary>展开其他候选</summary><div>{rest}</div></details></details>'
        )
    html = """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>哪些讲解值得换？</title><style>
body{margin:3em auto;background:#f2f5f4;color:#192c3b;font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1100px;padding:0 3%}
h1{margin:0;font-size:2em} small,strong{color:#007465}em{color:#9a4500;font-style:normal}summary{padding:12px;cursor:pointer;font-weight:600}summary:hover{background:#d9eeea}
details{margin:8px 0;background:white;border-radius:6px}article{padding:1em}div{display:grid;grid-template-columns:1fr 1fr}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}.card{padding:1em;background:#e5efef}h4{margin:.5em 0;color:#425674}.row.loss b{color:#b44615}.row.win b{color:#007465}
label{display:inline-block;padding:5px 9px;cursor:pointer}input:checked+label{background:#184660;color:white}
#loss:checked~main .row:not(.loss),#win:checked~main .row:not(.win),#gain:checked~main .row:not(.gain),#unknown:checked~main .row:not(.unknown),#math:checked~main .row:not(.math),#missing:checked~main .row:not(.missing){display:none}
@media(max-width:750px){div{display:block}body{font-size:14px}}
</style><body><small>LongTutor　/　140 名开发学生　/　2026.12.16</small>
<h1>哪些讲解值得换？</h1>
<p>展开后先看题目、教学策略和可引用历史，再对照旧回复和选稿结果。分数依次为历史利用、策略匹配、连贯性和易懂度。差值为选稿减旧联合 42。同一人有六份候选，缺分保留。</p>
<p>“只引答对题”只核单个方括号异题，无法保证文字和数学正确。后两项错误筛选覆盖六份候选中的任意一份。可在历史查无编号中查看第 42 人，在其他候选里核对题号 2197。</p>"""
    for k, t in [
        ("all", "全部"),
        ("loss", "分数降低"),
        ("win", "分数提高"),
        ("missing", "缺分"),
        ("gain", "新增只引答对题"),
        ("unknown", "历史查无编号"),
        ("math", "等式矛盾"),
    ]:
        count = (
            len(body)
            if k == "all"
            else sum(k in item.split('">')[0].split() for item in body)
        )
        html += f'<input type=radio name=f id="{k}" {"checked" if k == "all" else ""}><label for="{k}">{t} {count}</label>'
    html += "<main>" + "".join(body) + "</main></body></html>"
    assert html.count("<strong>") == 840 and html.count('class="row ') == 140
    (out / "逐人对照.html").write_text(html, "utf8")
    print(len(body), len(html), "checked")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
