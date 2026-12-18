"""Offline per-case inspection. Evaluation references are loaded only for display."""

import html

from .experiment import data, dump, inputs, packet, root, start

mem = root / "harness_memory_delta_20261216_r2"

release = root / "harness_release_20261216_r2"
escape = html.escape


def display(r, p, m):
    c, h = packet.tb.cc.unpack(p)
    new = r["positions"]
    old = r["old_positions"]
    refs = r["content"]
    diagnosis = r["reason"]
    assert r["id"] == p["sample_id"] == m["id"]
    gain = bool(set(refs) & set(new)) and not set(refs) & set(old)
    text = (
        "正文新增命中"
        if gain
        else (
            "正文命中"
            if set(refs) & set(new)
            else "正文未命中"
            if refs
            else "正文无可核引用"
        )
    )
    changed = r["old"] != r["released"]
    tags = (
        (" gain" if gain else "")
        + (" diff" if changed else "")
        + (" miss" if r["released"] != r["gold"] else "")
        + (" empty" if not new else "")
    )

    def line(header, value):
        return "<div><b>" + header + "</b><p>" + escape(value) + "</p></div>"

    rows = []
    for i in dict.fromkeys(new + old + diagnosis + refs):
        e = h[i - 1]
        marker = " · ".join(
            k
            for k, v in [
                ("新", new),
                ("旧", old),
                ("诊断引用", diagnosis),
                ("正文引用", refs),
            ]
            if i in v
        )
        rows.append(
            "<tr><td>"
            + str(i)
            + "</td><td>"
            + marker
            + "</td><td>"
            + escape(e)
            + "</td></tr>"
        )

    def verdict(z):
        if z["error"]:
            return "网络失败，计 0"
        if z["source"] == "exact":
            return "精确匹配"
        return "裁判通过" if z["ok"] else "裁判未通过"

    q2 = ""
    net = sum(q["difference"] for q in m["pairs"])
    if net > 0:
        tags += " plus"
    if net < 0:
        tags += " minus"
    for q in m["pairs"]:
        q2 += line(f"记忆查询 Q{q['k'] + 1}", q["question"])
        if q["op"] == "unchanged":
            q2 += line("两组相同，配对抵消", q["old_answer"] or "（空回答）")
        else:
            if q["before"]["error"] or q["after"]["error"]:
                tags += " failure"
            q2 += line("旧回答 · " + verdict(q["before"]), q["old_answer"])
            q2 += line("新回答 · " + verdict(q["after"]), q["new_answer"])
            if q["positions"]:
                q2 += line("日志位置", ", ".join(map(str, q["positions"])))
        q2 += line("参考答案", q["reference"])
    return (
        '<details class="case'
        + tags
        + '"><summary><strong>题 '
        + r["qid"]
        + "</strong>　学生 "
        + escape(r["id"].split("||")[0])
        + "　"
        + text
        + "　"
        + ("诊断改变" if changed else "诊断沿用")
        + "　"
        + ("✓" if r["released"] == r["gold"] else "诊断错误")
        + f"　记忆 {net:+d}"
        + "</summary><article>"
        + line("当前题", c)
        + line(
            "诊断　旧 / 新 / 参考", "  /  ".join([r["old"], r["released"], r["gold"]])
        )
        + "<table><tr><th>位置</th><th>入选与引用</th><th>原始历史</th></tr>"
        + "".join(rows)
        + "</table>"
        + q2
        + "</article></details>"
    )


def run(out):
    _, raw = inputs()
    rows = data.read_jsonl(release / "paired.jsonl")[-140:]
    cached = data.read_jsonl(mem / "paired.jsonl")[-140:]
    body = "\n".join(
        display(r, p, m) for r, p, m in zip(rows, raw[-140:], cached, strict=True)
    )
    summary = data.read_json(release / "summary.json")["dev"]
    assert (
        summary["content"]["win"] == body.count("case gain") == 14
        and body.count("<details") == 140
    )
    markup = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>旧题证据与诊断复核</title>
<style>body{font:16px/1.65 system-ui,'Microsoft YaHei';max-width:1050px;margin:4vh auto;padding:0 4vw;color:#193039;background:#f7f7f2}h1{font-size:clamp(26px,4vw,46px);line-height:1.25}small{color:#156255;letter-spacing:.1em}label{display:inline-block;padding:8px 14px;border:1px solid #bdcfc5;border-radius:24px;cursor:pointer;margin:4px 4px 13px 0}input{position:absolute;opacity:0}input:focus-visible+label{outline:2px solid}input:checked+label{background:#115f51;color:white}details{border-top:1px solid #ccd6d1;background:white}summary{cursor:pointer;padding:13px 18px;font-size:15px}summary strong{display:inline-block;width:92px}article{padding:0 20px 24px}p{margin:4px 0 18px;white-space:pre-wrap;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;margin-bottom:16px;font-size:14px;table-layout:fixed}td,th{padding:8px 10px;border:1px solid #d3deda;text-align:left;white-space:pre-line;overflow-wrap:anywhere}td:nth-child(1),th:first-child{width:9%}td:nth-child(2),th:nth-child(2){width:19%;color:#12675b}.gain strong,.diff strong{color:#09705a}#g:checked~section details:not(.gain),#d:checked~section details:not(.diff),#m:checked~section details:not(.miss),#e:checked~section details:not(.empty){display:none}article b{color:#585a5c;font-size:14px}</style>
<small>LONGTUTOR　 /　开发集 140 人　 /　2026.12.16</small>
<h1>哪道旧题被找回了？</h1>
<style>#plus:checked~section details:not(.plus),#minus:checked~section details:not(.minus),#failure:checked~section details:not(.failure){display:none}</style>
<p>正文引用找回 49 → 63 / 69　 ·　诊断正确 111 → 113 / 140　 ·　Memory 净增 24 / 420</p>
<p>北邮 deepseek-v4-flash 仅复核变化的 Memory，25 项改对、1 项改错。三次网络失败计 0，未重试。记忆差值是每人的净增正确数。</p>
<p>旧检索按 BM25 和知识点交替取三条。新检索分别考虑题面、消除时间影响后的相关性和原始作答顺序，最多三条。位置从 1 开始。没有可核引用的样本仍可展开。引用命中只核对题号，不能证明数学类比或教学效果。参考仅用于复核。图片占位符来自原始记录。</p>"""
    for key, title in [
        ("a", "全部"),
        ("plus", "记忆改善"),
        ("minus", "记忆下降"),
        ("failure", "网络失败"),
        ("g", "新增正文命中"),
        ("d", "诊断改变"),
        ("m", "诊断错误"),
        ("e", "空卡"),
    ]:
        markup += (
            f'<input type="radio" name="filter" id="{key}" '
            + ("checked" if key == "a" else "")
            + f'><label for="{key}">{title}</label>'
        )
    path = out / "逐人复核.html"
    path.write_text(markup + "<section>" + body + "</section></html>", encoding="utf8")
    dump(
        out / "config.json",
        {
            "ids": [r["id"] for r in rows],
            "sha": data.digest(path),
            "source": data.digest(release / "paired.jsonl"),
            "memory": data.digest(mem / "paired.jsonl"),
        },
    )
    print(path, body.count("<details"))


if __name__ == "__main__":
    start(run)
