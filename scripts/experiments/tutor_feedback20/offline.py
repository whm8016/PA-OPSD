"""Manual review ledger and independent arithmetic checks. No model and no API."""

from __future__ import annotations

import csv
import html
import itertools
import json
import re
import shutil
import sys
import traceback
from collections import Counter
from datetime import datetime

from ..dk_teacher128 import card, header, qid
from ..dk_teacher128.evidence import date, evidence
from . import DK, R, SRC, dump, lines, read, rows, sha
from .matched_inputs import PINS
from .panel import bind, origins

TITLES = {
    "V": "引文所指的修正有依据",
    "C": "须补条件或删无据推断",
    "N": "引文未必有实质错误",
    "X": "有反例或与卡片字段冲突",
    "-": "未进入旧稿教师",
}


def independent_proofs(fit):
    # Each test checks a stated local proposition, never a generated final answer.
    vals = [0, 1, 4, 7, 9]
    assert all(qid(fit[i]) == "1840" for i in (54, 71))
    assert all(
        "".join(str(x) for x in vals)
        in re.sub(r"\D", "", header(fit[i]).splitlines()[2])
        for i in (54, 71)
    )
    sums = {str(a): sum(vals) - a for a in vals}
    perms = sorted(
        int("".join(map(str, p)))
        for p in itertools.permutations(vals, 4)
        if p[0] and sum(p) % 3 == 0
    )
    assert len(perms) == 42 and {sum(map(int, str(x))) for x in perms} == {12, 21}
    assert qid(fit[85]) == "2284" and all(
        s in header(fit[85]) for s in ("AB$$长$$20", "AF$$长$$18", "BC$$长$$12")
    )
    a, b, h = 20, 12, 18
    assert a * h > a * b
    # Work in hundredths. The two values in tenths add to 508.
    assert qid(fit[120]) == "2807" and "50.8" in header(fit[120])
    cents = [n for n in range(5081) if n // 10 + (n + 5) // 10 == 508]
    assert cents == [2540, 2541, 2542, 2543, 2544]
    assert {(n // 10, (n + 5) // 10) for n in cents} == {(254, 254)}
    assert qid(fit[18]) == "1936"
    assert qid(fit[60]) == "4145" and card(fit[60])["同题型相关历史"] == [22, 31]
    classifier = SRC.parent / "study_cards/classifier_content.py"
    body = classifier.read_text("utf8")
    assert "sum(y for k, y, _ in related if k == target)" in body
    assert "sum(k == target for k, _, _ in related)" in body
    # Further reproducible findings are listed separately from the five counterexamples.
    assert qid(fit[125]) == "1120" and 4 * 79 + 8 + 79 + 4 + 8 == 415
    assert qid(fit[104]) == "2288" and 49 * 19 + 19 == 950 and 49 * 40 + 19 + 40 == 2019
    assert qid(fit[74]) == "1125" and card(fit[74])["同题型相关历史"] == [12, 18]
    return {
        "i71": dict(
            sum_after_dropping=sums, complete_orders=perms, remove_zero_or_nine=True
        ),
        "i85": dict(
            altitude_upper_bound=b,
            proposed_altitude=h,
            area_upper_bound=a * b,
            proposed_area=a * h,
        ),
        "i120": dict(candidates_in_hundredths=cents, results_in_tenths=[254, 254]),
        "i18": dict(
            triangle=[60, 60, 60], sides=[1, 1, 1], at_least_two_sides_equal=True
        ),
        "i60": dict(
            correct=22,
            total=31,
            field="同题型相关历史",
            source=str(classifier),
            sha=sha(classifier),
        ),
        "further_checks": dict(
            i125_divisor=79,
            i104_true_product_plus_19=950,
            i104_divisor=40,
            i74_card_count_pair=[12, 18],
        ),
    }


def render(data):
    esc = html.escape
    blocks = []
    for x in sorted(data, key=lambda v: ("XCNV-".index(v["code"]), v["i"])):
        i = x["i"]
        details = "\n\n".join(x["visible"]) or "无可引历史"
        blocks.append(f"""
<article data-code="{x["code"]}" id="i{i}">
<h2><a href="#i{i}">第 {i + 1} 份</a>　题 {x["qid"]}　{x["topic"]}　{TITLES[x["code"]]}</h2>
<p class="key">{esc(x["note"])}</p>
<div class="pair"><section><h3>420 SFT 的初稿</h3><p>{esc(x["draft"])}</p></section>
<section><h3>旧 DK 意见　{esc(x["kind"])}</h3><p>{esc(x["review"]) or "无可见文字"}</p>
<details><summary>核对题面与卡片</summary><p>{esc(x["question"])}</p><p>{esc(details)}</p><p>{esc(str(x["counts"]))}</p></details>
</section></div></article>""")
    controls = "".join(
        f'<button value="{k}">{v}（{sum(z["code"] == k for z in data)}）</button>'
        for k, v in TITLES.items()
    )
    return (
        """<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>128 份原稿与旧审稿意见逐条核查</title>
<style>body{font:16px/1.68 system-ui,"Microsoft YaHei",sans-serif;max-width:1120px;margin:auto;padding:24px;color:#193653;background:#f6f8fb}article{background:white;border:1px solid #d5dce4;border-radius:12px;padding:12px 24px;margin:16px 0}h2{font-size:18px}h3,summary{font-size:15px;color:#416183}p{white-space:pre-wrap;overflow-wrap:anywhere}.pair{display:grid;grid-template-columns:1fr 1fr;gap:26px}.key{padding:8px 14px;background:#ebf4f1}article[data-code=X] .key{background:#fff0db}a{color:#156965}button{margin:2px;padding:7px 10px;background:#fff;color:#245;border:1px solid #bbcbd6;border-radius:6px;cursor:pointer}button:focus,button:hover{background:#dce9fa}nav{position:sticky;top:0;background:#f6f8fb;padding:6px 0}summary{cursor:pointer}@media(max-width:770px){.pair{grid-template-columns:1fr}nav{position:static}article{padding:6px 12px}}</style>
<h1>128 份原稿与旧审稿意见逐条核查</h1>
<p>训练池同一批 128 人。旧 DK 教师采用 74 条，另 54 条只列来源。只核短引文及建议，未评价整篇教学。Codex 单人判读，文中题号和姓名均沿用原例。</p>
<nav><button value="all">全部</button>"""
        + controls
        + "</nav>"
        + "".join(blocks)
        + """<script>for (let b of document.querySelectorAll('button'))b.addEventListener('click',()=>{for(let a of document.querySelectorAll('article'))a.hidden=b.value!='all'&&a.dataset.code!=b.value;scrollTo({top:0})})</script></html>"""
    )


def run(out):
    fit, _ = bind()
    sample = R / "matched_smoke01"
    staged = read(sample / "inputs.json")["matched"]
    assert all(sha(DK / k) == h for k, h in PINS.items())
    assert staged["proof"] == sha(sample / "review_proof.jsonl")
    proofs = independent_proofs(fit)
    dump(out / "proofs.json", proofs)
    docs = rows(sample / "review_proof.jsonl")
    cases = rows(sample / "cases.jsonl")
    draft = rows(DK / "draft01/result/draft.jsonl")
    joint = rows(DK / "joint01/result/rollouts.jsonl")
    raw = origins(False)
    with (SRC / "review_notes.tsv").open(encoding="utf8") as f:
        notes = {int(x["index"]): x for x in csv.DictReader(f, delimiter="\t")}
    assert len(notes) == 74 and set(notes) == {x["i"] for x in docs if x["accepted"]}
    result = []
    for i, (row, ref, c, y, z) in enumerate(
        zip(fit, docs, cases, draft, joint, strict=True)
    ):
        assert row["id"] == ref["id"] == c["id"] == y["id"] == z["id"]
        assert c["i"] == ref["i"] == i and y["content"] == c["draft"]
        note = notes.get(
            i,
            {
                "code": "-",
                "qid": qid(row),
                "note": "未进入旧联合加审稿教师，本次不判定其数学或教学质量。",
            },
        )
        assert note["qid"] == qid(row) and note["code"] in TITLES
        ev = evidence(row, raw[row["id"]])
        latest = max((date(x) for x in ev["prior"]), default=None)
        stats = card(row)
        visible = stats.pop("可引用历史")
        vals = stats["同题型相关历史"]
        seq = re.compile(rf"\[{vals[0]}\](?:、|题和)\[{vals[1]}\]")
        result.append(
            dict(
                id=row["id"],
                i=i,
                qid=qid(row),
                question=header(row),
                visible=visible,
                counts=stats,
                last_time=latest,
                latest_qids=[
                    x.splitlines()[0] for x in ev["prior"] if date(x) == latest
                ],
                code=note["code"],
                note=note["note"],
                topic=ref["topic"] or "未采用",
                kind=ref["kind"],
                draft=y["content"],
                review=ref["review_text"],
                count_pair_both=bool(
                    seq.search(y["content"]) and seq.search(z["response"])
                ),
                quoted_eligible=c["claim"]["eligible"],
            )
        )
    assert len(result) == 128 and result[74]["count_pair_both"]
    assert {"[419]", "[420]", "[421]"} <= set(result[38]["latest_qids"])
    count = Counter(x["code"] for x in result)
    assert count == {"V": 47, "C": 17, "N": 5, "X": 5, "-": 54}
    assert [x["i"] for x in result if x["code"] == "X"] == [18, 60, 71, 85, 120]
    groups = list(dict.fromkeys(x["topic"] for x in result if x["code"] != "-"))
    summary = dict(
        n=128,
        used=74,
        manual=74,
        reviewer="Codex",
        api=0,
        gpu=0,
        new_steps=0,
        desk_counts=count,
        source=Counter(x["kind"] for x in result),
        by_topic={
            t: Counter(x["code"] for x in result if x["topic"] == t) for t in groups
        },
        ids_count_pair_both=[x["i"] for x in result if x["count_pair_both"]],
        count_note="Observed co-occurrence only; no claim about copying.",
        topics_preexisting=True,
        exploratory_posthoc=True,
        sealed=False,
    )
    dump(out / "summary.json", summary)
    lines(out / "by_person.jsonl", result)
    (out / "逐稿审查.html").write_text(render(result), "utf8")
    assert (out / "逐稿审查.html").read_text("utf8").count("<article ") == 128
    md = [
        "# DK 能定位原文，给的修改就一定对吗",
        "",
        "2026-12-20。Codex 单人事后判读。固定训练池 128 人，复用 420 SFT 已写好的初稿和旧 DK 备课意见。未新生成、未训练、未使用开发集结果选例、未调用 API。原题按 [逐稿审查](逐稿审查.html) 的人类序号标记，下表只看所引片段与改法，不审整篇稿。",
        "",
        "旧流程采用 74 条有定位的修改。其余 54 条均留在总分母，含 31 条保留、12 条未定位和 11 条达到上限。这 54 条未在这里另做语义裁定。",
        "",
        "|既有主题|有依据|须补条件|原句未必错|反例或字段冲突|",
        "|---|---:|---:|---:|---:|",
    ]
    for t, g in summary["by_topic"].items():
        md.append("|" + t + "|" + "|".join(str(g[k]) for k in "VCNX") + "|")
    md.extend(
        [
            "|总计|47|17|5|5|",
            "",
            "## 先核对这五条",
            "",
            "|序号|题号|复核|",
            "|---|---|---|",
        ]
    )
    for x in result:
        if x["code"] == "X":
            md.append(
                f"|[{x['i'] + 1}](逐稿审查.html#i{x['i']})|{x['qid']}|{x['note']}|"
            )
    md.extend(
        [
            "",
            "第 72、86、121 份各有一项主张可由题面数学条件推翻。第 19 份按“两条边相等”不排除第三条也相等的字面解释。第 61 份按已给的同题型统计字段解释，若只谈两条可见旧题，应限定指代。第 55 与 72 份针对同一道题 1840 给出相互矛盾的意见。完整枚举见 [独立核算](proofs.json)。",
            "",
            "第 75 份的卡片有同题型统计 [12, 18]，没有这两条旧题。旧初稿称做对过 [12]、[18]，联合采样问学生回想 [12]题和[18]题。初次程序只认顿号连接，断言失败后保留 [记录](../review_audit01/run.log)，重算加入“题和”连接。共现不能证明复制路径，需另做等值字段改写对照。",
            "",
            "有依据的 47 条也可能包含最终答案，仅可视为备课候选。现有证据支持把引文定位、事实核算、建议边界分开。不能把剩余 27 条都算成错，更不能把这次判读当作官方分数、跨题泛化或自主进化收益。",
            "",
            "[128 份记录](by_person.jsonl) · [计数](summary.json) · [判读清单](review_notes.tsv) · [代码和样本](manifest.json)",
        ]
    )
    (out / "判读.md").write_text("\n".join(md) + "\n", "utf8")
    print(json.dumps(summary, ensure_ascii=False))


def main(tag):
    assert re.fullmatch("[a-z0-9_]+", tag)
    out = R / tag
    out.mkdir(parents=True)
    for name in ("offline.py", "review_notes.tsv"):
        shutil.copyfile(SRC / name, out / name)
    dump(
        out / "manifest.json",
        dict(
            command=sys.argv,
            started=datetime.now().astimezone().isoformat(),
            input_pins=PINS,
            samples=[x["id"] for x in rows(R / "matched_smoke01/cases.jsonl")],
            code_sha=sha(out / "offline.py"),
            notes_sha=sha(out / "review_notes.tsv"),
            source_job="matched_smoke01",
            fit=128,
            dev=0,
            train=0,
            api=0,
        ),
    )
    try:
        run(out)
    except Exception:
        (out / "run.log").write_text(traceback.format_exc(), "utf8")
        dump(out / "status.json", dict(ok=False))
        raise
    (out / "run.log").write_text(
        "Completed 128 rows. No API or model execution.\n", "utf8"
    )
    dump(
        out / "status.json",
        dict(ok=True, files={p.name: sha(p) for p in out.iterdir()}),
    )


if __name__ == "__main__":
    main(sys.argv[1])
