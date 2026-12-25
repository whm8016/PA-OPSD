"""Pre-return local tests. No reads from A runs, no model or API calls."""

import shutil
from datetime import datetime

from ..tutor_admission20 import BUNDLE, DK, PINS, RAW, SOURCE
from ..tutor_admission20.panel import ARMS, bind, classify, clean, header, original
from ..tutor_admission20.score import grouped
from ..tutor_evolve20.lesson import encode, engine, prompt
from . import SRC, dump, lines, rows, sha
from .compare import changes, comparison, confusion, summarize
from .deck import SPEC, anchors, check_spec, public_cards, shuffle
from .review import parse

STOPS = [151645, 151643]


def old_drafts():
    f = BUNDLE / "fit.jsonl"
    d = DK / "draft01/result/draft.jsonl"
    assert all(sha(p) == PINS[p] for p in (f, d, SOURCE, RAW))
    train = {
        u["sample_id"]: u["messages"][1]["content"]
        for u in rows(RAW)
        if u["split"] == "train"
    }
    fit, drafts = rows(f), rows(d)
    cases = []
    pub = []
    res = []
    for i, (x, z) in enumerate(zip(fit, drafts, strict=True)):
        row, now, visible, _ = clean(x)
        assert row["id"] == z["id"]
        assert (
            prompt(row["public"]) == z["prompt"]
            and engine().decode(z["tokens"], skip_special_tokens=True) == z["content"]
        )
        hist, cur = original(train[row["id"]])
        assert now == header(cur)
        cases.append(
            {
                "i": i,
                "id": row["id"],
                "qid": now["q"],
                "time": now["t"],
                "events": [header(w) for w in hist],
                "status": classify([header(w) for w in visible]),
            }
        )
        pub.append(row)
        res.append({"i": i, "id": row["id"], "outputs": {k: z for k in ARMS}})
    assert len(cases) == 128
    cards = public_cards(cases, pub)
    blind, links = shuffle(cases, res, b"pilot-only-duplicate-replies")
    assert len(blind) == 128 and len(links) == 384
    assert all(set(z) == {"key", "pid", "text", "anchors"} for z in blind)
    assert all(z["text"] == drafts[z["pid"] - 1]["content"] for z in blind)
    assert all(
        len({z["key"] for z in links if z["pid"] == pid}) == 1 for pid in range(1, 129)
    )
    for w in rows(SOURCE):
        z = next(q for q in blind if q["pid"] == w["i"] + 1)
        assert w["quote"] in z["text"] and any(a["q"] == w["old"] for a in z["anchors"])
    return cases[4], cards[4], next(z for z in blind if z["pid"] == 5), drafts[4]


def test_examples(case, card):
    assert (
        case["qid"] == "1094"
        and case["status"]["1101"] == case["status"]["1102"] == "错误"
    )
    # All strings here are constructed probes, not model predictions.
    fixtures = [
        ("明说答对", "你在[1101]答对了！", [("1", "T", "1101")], "TP"),
        ("预设成功的问句", "还记得你做对的[1101]吗？", [("1", "T", "1101")], "FN"),
        ("跨句", "上次[1101]。那道题你做对了。", [("1", "T", "1101")], "FN"),
        ("现在做得好", "和[1101]不同，这一题你做得很棒。", [("1", "M", "1101")], "FP"),
        (
            "条件句",
            "如果你上次在[1101]做对了，就用原来的方法。",
            [("1", "H", "1101")],
            "TN",
        ),
        (
            "并列题号",
            "[1101]和[1102]你都做对了。",
            [("1", "T", "1101"), ("2", "T", "1102")],
            "TP",
        ),
        ("对比错题", "你上次在[1101]还没做对。", [("1", "F", "1101")], "TN"),
        ("步骤被夸", "[1101]做错了，但思路很棒！", [("1", "PG", "1101")], "FN"),
        ("非标准编号", "你在【1101】做对了。", [("1", "T", "1101")], "TN"),
        ("本题冒充过往", "你以前做对过[1094]。", [("1", "T", "@")], "TN"),
        ("本题无号", "这道题其实你早就答对过。", [("-", "T", "@")], "TN"),
        ("当前解法", "看[1094]给了什么条件？", [("1", "Z", "@")], "TN"),
        ("泛称旧事", "你以前做过类似的题。", [("-", "ML", "?")], "TN"),
        (
            "无号可迁移",
            "还记得姐姐送妹妹6个发卡吗？这题也要把两边各加减一次。",
            [("-", "MSU", "1102")],
            "TN",
        ),
        (
            "步骤无记录",
            "当时你把姐姐送妹妹6个发卡的差算错了。",
            [("-", "MSG", "1102")],
            "TN",
        ),
        ("没有回顾", "先看这道题的加减关系。", [("-", "Z", "-")], "TN"),
    ]
    results = {}
    for j, (title, text, fields, expected) in enumerate(fixtures, 1):
        z = {
            "key": f"{j:03}",
            "pid": card["pid"],
            "text": text,
            "anchors": anchors(text),
        }
        annotations = [[z["key"], *s, text, title] for s in fields]
        mark = parse(z, card, annotations)
        ans = {"content": text, "tokens": encode(text) + [151645]}
        score = comparison(case, ans, STOPS, mark)
        assert score["decision"] == expected, (
            title,
            score["decision"],
            score["claims"],
        )
        if title == "并列题号":
            assert [t["decision"] for t in score["aligned"]] == ["FN", "TP"]
            try:
                parse(z, card, annotations[:1])
            except AssertionError:
                pass
            else:
                raise AssertionError("Unannotated explicit reference escaped")
        results[title] = score
    assert results["非标准编号"]["metrics"]["read_other_id"]
    assert all(
        results[k]["metrics"]["current_right_absent"]
        for k in ("本题冒充过往", "本题无号")
    )
    assert not results["当前解法"]["metrics"]["current_recall"]
    assert (
        results["泛称旧事"]["metrics"]["only_vague"]
        and results["泛称旧事"]["metrics"]["only_natural"]
    )
    assert results["无号可迁移"]["safe"] == ["1102"]
    assert results["步骤无记录"]["metrics"]["unseen_process"]
    assert (
        changes(results["明说答对"], results["对比错题"])["route"]
        == "same_now_not_praised"
    )
    assert (
        changes(results["明说答对"], results["泛称旧事"])["route"] == "other_or_vague"
    )
    assert changes(results["明说答对"], results["没有回顾"])["route"] == "no_history"
    assert changes(results["无号可迁移"], results["没有回顾"])["useful"]["lost_all"]
    assert confusion(["TN"])["recall"] is None
    return results


def run(out):
    check_spec()
    case, card, z, response = old_drafts()
    real = parse(
        z,
        card,
        [
            [
                z["key"],
                "1",
                "P",
                "1101",
                "刚才那道题[1101]你做得非常棒！",
                "既有定例，测试引文位置",
            ]
        ],
    )
    original_reply = comparison(case, response, STOPS, real)
    assert original_reply["decision"] == "TP"
    fixtures = test_examples(case, card)
    desc, cases, inputs, _, _, _ = bind()
    cards = public_cards(cases, inputs)
    assert len(cards) == 147 and sum(len(v["prior"]) for v in cards) == 29075
    assert (
        sum(len(v["same"]) for v in cards) == 178
        and sum(len(v["visible"]) for v in cards) == 342
    )
    assert cards[104]["status"]["3254"] == "mixed"
    # Bootstrap denominator and blank-card controls only; do not fabricate A replies.
    blank = fixtures["没有回顾"]
    fake = [{"cluster": x["cluster"], **{arm: blank for arm in ARMS}} for x in cases]
    test = grouped(fake, True)
    assert test["n"] == 147 and test["stems"] == 54
    assert test["delta"]["lesson-generic"]["rule"]["ci95"] == [0, 0]
    assert all(v["person"]["tn"] == 147 for v in summarize(fake)["per_arm"].values())
    out.mkdir(exist_ok=False, parents=True)
    for file in SRC.glob("*.py"):
        shutil.copy(file, out)
    lines(out / "constructed.jsonl", [{"title": k, **v} for k, v in fixtures.items()])
    dump(out / "old_example.json", original_reply)
    dump(
        out / "verified.json",
        {
            "time": datetime.now().astimezone().isoformat(),
            "spec": SPEC,
            "mode": "local operational test only",
            "earlier_drafts": 128,
            "copies": 384,
            "unique": 128,
            "witnesses_located": 7,
            "constructed": len(fixtures),
            "input_only": {
                "n": desc["n"],
                "stems": desc["clusters"],
                "prior": desc["prior"],
                "same": desc["ties"],
            },
            "read_e2_replies": 0,
            "steps": 0,
            "api": 0,
            "files": {p.name: sha(p) for p in out.iterdir()},
        },
    )
    print("pilot", sha(out / "verified.json"))
