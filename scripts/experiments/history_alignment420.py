"""Read-only provenance audit for the original SFT420 card and gold feedback."""

import json, re, sys, traceback
from pathlib import Path
from collections import Counter, defaultdict
from .clean420 import R, rows, lines, dump, textsha, sha, source
from .clean420.verify import DATA
from .clean420.freeze import load_clean
from .study_cards.trajectory import make_card
from .diagnoser_evidence.evidence import fields

BASE = Path("outputs/pa_opsd/history_alignment420_20261222_r1")
FIXED = R / "final02"
PIN = "d97e0b355f680d0711e4e94478d2a3e16573496cb65659831309971881f5ad79"
ALIAS = {"多边形的内角和", "多边形内角和"}
STEM = re.compile(r"(?:[三四五六七八九十百\d多]+边形|三角形)的?内角和")


def cue(t):
    # Scope limited to one known concept. No gold, qid, diagnosis, result or position in relevance.
    body = t.split("知识点:")[0].replace("$", "")
    return bool(STEM.search(body)), bool(ALIAS.intersection(fields(t)["concepts"]))


def words(text):
    body = text.split("知识点:")[0].split("\n", 1)[1].split("\nA:")[0]
    body = re.sub(r"question_\d+-image_\d+|^(单选|填空):|\s|\$", "", body)
    body = re.sub(r"\d+", "#", body)
    return set(zip(body, body[1:]))


def shadow(now, options, seen):
    """One extra distinct question. Never read gold or modify the actual prompt."""
    c = fields(now)
    tags = set(c["concepts"])
    terms = words(now)
    scores = []
    for t in options:
        prev = fields(t)
        n = prev["qid"]
        if n in seen or n == c["qid"]:
            continue
        assert prev["date"] < c["date"]
        past = set(prev["concepts"])
        a = len(past & tags) / len(past | tags)
        b = words(t)
        lexical = len(b & terms) / max(1, len(b | terms))
        scores.append((n, prev["date"], a, lexical))
    if not scores:
        return {}
    return {
        name: max(scores, key=lambda v: (fn(v), v[1]))[0]
        for name, fn in [
            ("recent", lambda v: 0),
            ("tag", lambda v: v[2]),
            ("word", lambda v: v[3]),
            ("combined", lambda v: v[2] + v[3]),
        ]
    }


def audit(out):
    if not __debug__:
        raise ValueError("assertions required")
    raw = source()
    clean = load_clean(FIXED, PIN)
    ev = list(rows(FIXED / "evidence.jsonl"))
    gold = {v["_key"]: v for v in rows(DATA / "human_an_updated.jsonl")}
    keys = {v["id"] for v in raw}
    hist = {
        k: r
        for r in rows(DATA / "history_features_lastq.jsonl")
        if (k := str(r["uid"]) + "||" + textsha(r["question_info"])) in keys
    }
    assert len(hist) == 420
    html = (FIXED / "逐条对照.html").read_text(encoding="utf8")
    marker = '<script type="application/json" id="payload">'
    prefix, rest = html.split(marker)
    body, suffix = rest.split("</script>", 1)
    pack = json.loads(body)
    counts = Counter()
    audit_rows = []
    for i, (r, v, e, x) in enumerate(
        zip(raw, clean, ev, pack["items"], strict=True), 1
    ):
        key = r["id"]
        h = hist[key]
        now = h["question_info"]
        old = h["history_info"]
        assert key == e["id"] == v["id"] and x["i"] == i == e["i"]
        assert gold[key]["content"] == r["content"] == x["before"]
        assert now == e["question"] == x["now"] and x["after"] == v["content"]
        card = make_card(now, old)
        public = json.loads(
            r["public"][1]["content"].split("学情记录\n")[1].splitlines()[0]
        )
        reasons = defaultdict(list)
        for kind, y in card["evidence"].items():
            reasons[y["pos"]].append(kind)
        assert (
            [old[j - 1] for j in reasons]
            == public["可引用历史"]
            == [a["text"] for a in x["hist"]]
        ), i
        assert card["related"] == public["相关作答数"]
        current = fields(now)
        tags = set(current["concepts"])
        cited = set(re.findall(r"\[(\d+)\]", r["content"])) - {current["qid"]}
        assert cited == set(e["original_refs"])
        seen = set()
        matches = []
        probe = []
        options = []
        earlier = set()
        shared_refs = set()
        c_now = any(cue(now))
        for pos, t in enumerate(old, 1):
            u = fields(t)
            gap = (current["date"] - u["date"]).total_seconds()
            assert gap >= 0
            shared = sorted(tags.intersection(u["concepts"]))
            entry = dict(
                pos=pos,
                text=t,
                num=u["qid"],
                gap=gap,
                shared=shared,
                why=reasons.get(pos, []),
            )
            if pos in reasons:
                assert gap > 0
                seen.add(u["qid"])
            if shared and gap > 0 and u["result"] in ("正确", "错误"):
                options.append(t)
            if u["qid"] in cited:
                matches.append(entry)
                if gap > 0:
                    earlier.add(u["qid"])
                    if shared:
                        shared_refs.add(u["qid"])
            if not reasons and c_now and gap > 0:
                stem, alias = cue(t)
                if stem or alias:
                    probe.append(dict(entry, stem=stem, alias=alias))
        probe.sort(key=lambda a: (not a["stem"], a["gap"], a["pos"]))
        extra = shadow(now, options, seen)
        absent = cited - seen
        assert absent == set(x["outside"]) and {a["num"] for a in matches} == cited
        tie = absent - earlier
        eligible = absent & earlier
        counts["extra_available"] += bool(extra)
        for name, qid in extra.items():
            counts["hit_" + name] += qid in eligible
            counts["full_" + name] += bool(absent and absent == {qid})
        counts["outside"] += bool(absent)
        counts["only_strict_outside"] += bool(absent and not tie)
        counts["any_same_time_only"] += bool(tie)
        counts["any_earlier_outside"] += bool(eligible)
        counts["any_no_tag"] += bool(eligible - shared_refs)
        counts["any_not_selected"] += bool(eligible & shared_refs)
        counts["mixed_earlier"] += bool(
            eligible - shared_refs and eligible & shared_refs
        )
        counts["empty"] += not reasons
        counts["empty_with_alias"] += any(t["alias"] for t in probe)
        counts["empty_with_stem"] += any(t["stem"] for t in probe)
        counts["empty_with_probe"] += bool(probe)
        counts["empty_still"] += not (reasons or probe)
        counts["cards_reproduced"] += 1
        counts["displayed_events"] += len(reasons)
        counts["same_time_entries"] += card["ties"]
        counts["people_with_ties"] += bool(card["ties"])
        counts["top_septagon"] += bool(probe and probe[0]["num"] == "2201")
        info = dict(
            i=i,
            n=len(old),
            related=card["related"],
            tied=card["ties"],
            official=h["features"]["related_concept_count"],
            goldLast=h["features"].get("related_last_correct_question_info"),
            tags=sorted(tags),
            oldRefs=sorted(cited),
            matches=matches,
            tie=sorted(tie),
            miss=sorted(eligible - shared_refs),
            rank=sorted(eligible & shared_refs),
            selected=[
                dict(
                    pos=k,
                    why=why,
                    shared=sorted(tags & set(fields(old[k - 1])["concepts"])),
                )
                for k, why in reasons.items()
            ],
            probe=probe,
            shadow=extra,
        )
        x["audit"] = info
        audit_rows.append(dict(info, key=key))
    lines(out / "alignment.jsonl", audit_rows)
    dump(out / "counts.json", counts)
    print(dict(counts))
    assert counts["outside"] == 187 and counts["any_same_time_only"] == 100
    assert (
        audit_rows[366]["tie"] == ["420"]
        and audit_rows[390]["probe"][0]["num"] == "2201"
    )
    payload = (
        json.dumps(pack, ensure_ascii=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )
    page = decorate(prefix + marker + payload + "</script>" + suffix)
    with (out / "历史来源对照.html").open("x", encoding="utf8") as f:
        f.write(page)


def decorate(page):
    def swap(a, b):
        nonlocal page
        assert page.count(a) == 1, a
        page = page.replace(a, b)

    swap("教学回复逐条对照</h1>", "金标和学情卡用的是哪道题？</h1>")
    page = re.sub(
        r"<aside>.*?</aside>",
        '<aside><b>420 人 · 历史来源核对</b>　金标按原序列取历史。原学情卡只从时间严格更早的记录按知识点筛选。下方区分金标原文、模型输入、短版改稿和离线补查。题号只用于查证。<br><button id="a367">看 367 行 · 同时刻</button> <button id="a391">看 391 行 · 标签漏检</button> <button id="allRows">看全部</button></aside>',
        page,
        count=1,
    )
    swap(
        "const flags={",
        """const flags={
     "卡外 · 只有同一时刻":x=>x.audit.tie.length,
     "卡外 · 更早但标签未中":x=>x.audit.miss.length,
     "卡外 · 更早且匹配但未选":x=>x.audit.rank.length,
     "空卡 · 内角和补查有候选":x=>x.audit.probe.length,""",
    )
    swap(
        'const duo=add(card,"div","","compare");',
        r"""
 const a=x.audit;
 const overview=add(card,"div","","why");
 add(overview,"h3","历史是怎样筛出来的？");
 add(overview,"p","原始历史 "+a.n+" 条，其中同一时刻 "+a.tied+" 条。原始相关作答 "+a.official+" 条。项目按时间严格更早和标签交集筛出 "+a.related+" 条，学情卡实际展开 "+x.hist.length+" 条。");
 add(overview,"small","本题知识点　"+a.tags.join(" / "));
 if(a.goldLast)add(overview,"p","原数据的最近相关答对题　"+a.goldLast.split("\n")[0]+"　"+when(a.goldLast),"muted");
 function draw(z,box,badge,warning){
  const b=add(box,"div","","event");
  pill(b,badge,warning?"warn":"good");add(b,"b","　题 "+z.num+" · 原序列第 "+z.pos+" 条");
  add(b,"p",when(z.text)+"　"+(z.gap>0?"早于本题 "+(gap(z.gap)||z.gap+" 秒"):"与本题时间戳相同")+"　"+z.text.split("结果: ").pop(),"muted");
  add(b,"p",stem(z.text));
  add(b,"small","原始标签　"+z.text.split("知识点:").pop().split("\n")[0]);
 }
 const orig=fold(card,"金标正文引用的旧题　·　按方括号题号回查",true);
 if(!a.oldRefs.length)add(orig,"p","未检出非当前题的方括号编号。无编号描述仍需按语义核查。","muted");
 for(const z of a.matches){
  let why=z.why.length?"卡内 · "+z.why.join("、"):!z.gap?"卡外 · 同一时刻，顺序在前但时间无法区分":!z.shared.length?"卡外 · 标签无交集":"卡外 · 有交集但未选入卡";
  draw(z,orig,why,!z.why.length);
 }
 if(a.probe.length){
  const probe=fold(card,"离线补查 · 多边形内角和　"+a.probe.length+" 条",true);
  add(probe,"p","这些是原始历史中严格更早的候选，原卡和短版训练输入都没有加入。按题干直接命中优先，再按间隔排序。","muted");
  for(const z of a.probe)draw(z,probe,[z.stem?"题干命中":"",z.alias?"标签归一后匹配":""].filter(Boolean).join("、"),false);
 }
 const duo=add(card,"div","","compare");""",
    )
    swap('["修订稿回复",x.after', '["V1 短版回复（仅作比较）",x.after')
    swap(
        'const hf=fold(card,"可见历史　"',
        'const hf=fold(card,"模型输入 · 学情卡实际展开　"',
    )
    swap(
        "function event(parent,h){",
        """add(hf,"p","按最近正确、最相似正确、最近错误、最相似错误取记录，再按位置去重。下列序号指原学情卡中的位置。","muted");
 function event(parent,h){""",
    )
    swap(
        'add(head,"b","卡内第 "+h.pos+" 条 · 题号 "+h.num);',
        """add(head,"b","卡内第 "+h.pos+" 条 · 题号 "+h.num);
  const picked=a.selected[h.pos-1];
  add(b,"p","原序列第 "+picked.pos+" 条　"+picked.why.join("、")+"　共同标签　"+picked.shared.join(" / "),"muted");""",
    )
    swap("其他可见旧题 · ", "同一张卡里短版没有引用的旧题 · ")
    swap(
        "...x.hist.map(h=>h.text)",
        "...x.hist.concat(x.audit.matches,x.audit.probe).map(h=>h.text)",
    )
    swap(
        "show(pos+1,true);search();",
        """show(pos+1,true);
 function jump(n){$("filters").reset();$("idx").value=n;search()}
 $("a367").onclick=()=>jump("367");$("a391").onclick=()=>jump("391");$("allRows").onclick=()=>jump("");
 jump(/^#\\d+$/.test(location.hash)?location.hash.slice(1):"367");""",
    )
    return page


if __name__ == "__main__":
    out = BASE / sys.argv[1]
    out.mkdir(parents=True)
    dump(
        out / "config.json",
        dict(
            code=sha(Path(__file__)),
            files={
                str(f): sha(f)
                for f in [
                    FIXED / "release.json",
                    DATA / "history_features_lastq.jsonl",
                    DATA / "human_an_updated.jsonl",
                    Path("scripts/experiments/study_cards/trajectory.py"),
                    Path("scripts/experiments/diagnoser_evidence/evidence.py"),
                ]
            },
            ids=[r["id"] for r in source()],
            api=0,
            gpu=False,
        ),
    )
    try:
        audit(out)
        dump(out / "status.json", dict(done=True, html=sha(out / "历史来源对照.html")))
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc(), encoding="utf8")
        raise
