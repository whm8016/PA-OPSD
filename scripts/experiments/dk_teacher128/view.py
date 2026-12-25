"""Local evidence viewer. Never include IDs, credentials or reasoning traces."""

import sys
from html import escape as esc
from statistics import mean

from . import ARMS, R, card, header, load, qid, rows


def block(title, text):
    return "<section><h3>" + esc(title) + "</h3><div>" + esc(text) + "</div></section>"


def view(dev=False, folder=None):
    xs = load()[int(dev)]
    if dev:
        result = rows(folder / "responses.jsonl")
    else:
        draft = rows(R / "draft.jsonl")
        feedback = rows(R / "feedback_source.jsonl")
        demo = rows(R / "demo_source.jsonl")
    refs = rows(R / ("history_dev.jsonl" if dev else "history_fit.jsonl"))
    title = "开发集四组首答" if dev else "初稿、示范与审稿"
    page = [
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{margin:0 auto;max-width:1190px;background:#f4f6f8;color:#19364b;font:16px/1.65 "Microsoft Yahei",sans-serif;padding:1.4rem}header{position:sticky;top:0;background:#f4f6f8;padding:.55em 0;border-bottom:2px solid #a9c1c6;z-index:1}h1{font-size:1.6rem;margin:0}summary{cursor:pointer;font-weight:600;padding:.8em .6em}details{margin:7px 0;background:white;border-radius:8px;border:1px solid #d6e2e5}main{display:grid;grid-template-columns:1fr 1fr;padding:0 .7em;gap:.8em}section{background:#f3f7f8;padding:1em;border-radius:7px;margin-bottom:.7em;min-width:0}div{white-space:pre-wrap;overflow-wrap:anywhere}h3{font-size:1rem;color:#006b68;margin:0 0 .6em;}input,button,select{font:inherit;padding:.3em .5em;border-radius:6px;border:1px solid #a9c1c6;color:inherit;background:white}small{margin-left:1em}select{max-width:90%}button{cursor:pointer}@media(max-width:780px){main{grid-template-columns:1fr}header{position:static}body{padding:.5em}}</style><title>"""
        + title
        + "</title><h1>"
        + title
        + "</h1>"
    ]
    page.append(
        "<p>"
        + (
            "同一学生的四组正文按相同输入生成。分数依次为历史、策略、连贯、易懂，最后列裁判独立总评。引用检查只核对明确写出的方括号题号。"
            if dev
            else "“采用”仅表示引文可以定位。反馈是对旧稿的意见，未验证每一处数学结论。编号从 1 开始。"
        )
        + "</p>"
    )
    opts = ["有图片占位", "无图片占位"] + (
        ["反馈组升分", "反馈组降分", "四维打平"]
        if dev
        else ["采用审稿", "沿用备课", "示范截断", "初稿引用卡外题号"]
    )
    page.append(
        '<header><input id="q" placeholder="搜题号或关键词" size="16"> <select id="sel"><option value="">全部记录</option>'
        + "".join("<option>" + s + "</option>" for s in opts)
        + '</select> <button id="reset">重置</button><small id="cnt"></small></header>'
    )
    for i, x in enumerate(xs):
        tags = [opts[int("image_" not in header(x))]]
        public = x["public"][1]["content"]
        body = block(
            "当时能看到的题目",
            header(x)
            + "\n预测诊断"
            + public.split("\n预测诊断")[-1].split("请直接")[0],
        ) + block("可引用历史", "\n\n".join(card(x)["可引用历史"]) or "无")
        if not dev:
            tags.append("采用审稿" if feedback[i]["used"] else "沿用备课")
            if not demo[i]["used"]:
                tags.append("示范截断")
            if refs[i]["draft"]["outside"]:
                tags.append("初稿引用卡外题号")
            body += (
                block("420 SFT 初稿", draft[i]["content"])
                + block("DeepSeek 意见", feedback[i]["text"] or "没有完整意见")
                + block("原参考", x["content"])
                + block("DeepSeek 独立示范", demo[i]["text"] or "没有完整输出")
            )
        else:
            grades = {}
            for k, label in zip(
                ARMS, ["原参考续训", "DeepSeek 示范", "联合自蒸馏", "加审稿的自蒸馏"]
            ):
                z = result[i][k]
                assert z["id"] == x["id"]
                sc = z["judgment"].get("scores")
                vals = (
                    [
                        sc[t + "_score"]
                        for t in [
                            "history",
                            "strategy",
                            "coherence",
                            "comprehension",
                            "overall",
                        ]
                    ]
                    if sc
                    else []
                )
                note = " / ".join(map(str, vals)) if sc else "未评分"
                if sc:
                    grades[k] = mean(vals[:4])
                outside = refs[i][k]["outside"]
                body += block(
                    label + "   " + note,
                    z["pred"]
                    + (
                        "\n\n学情卡外的显式题号  " + "、".join(outside)
                        if outside
                        else ""
                    ),
                )
            if "feedback" in grades and "joint" in grades:
                delta = grades["feedback"] - grades["joint"]
                tags += [
                    "反馈组升分"
                    if delta > 0
                    else "反馈组降分"
                    if delta < 0
                    else "四维打平",
                    f"{delta:+.2f}",
                ]
        page.append(
            f'<details data-tag="{" ".join(tags)}"><summary>{i + 1:03d}　题号 {esc(qid(x))}　{esc(x["prediction"])}　{"　".join(tags)}</summary><main>{body}</main></details>'
        )
    page.append(
        """<script>const $=i=>document.getElementById(i),ds=[...document.querySelectorAll("details")];function change(){let n=0;for(const d of ds){d.hidden=!d.dataset.tag.includes($("sel").value)||!d.textContent.includes($("q").value.trim());n+=!d.hidden} $("cnt").textContent=n+" / "+ds.length} $("q").oninput=$("sel").onchange=change;$("reset").onclick=()=>{$("q").value=$("sel").value="";ds.forEach(d=>d.open=false);change()};change()</script></html>"""
    )
    dest = (folder if dev else R) / (title + ".html")
    with dest.open("x", encoding="utf8") as file:
        file.write("\n".join(page))
    print(dest, len(xs))


if __name__ == "__main__":
    view(len(sys.argv) > 1, R / sys.argv[1] if len(sys.argv) > 1 else None)
