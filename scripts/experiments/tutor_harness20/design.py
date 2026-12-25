"""Use the existing, verified training card and fixed 128-person selection. CPU only."""

import json
import re
from collections import Counter
from functools import lru_cache
from statistics import mean

from tokenizers import Tokenizer

from ..dk_teacher128 import load
from . import (
    ARMS,
    BASE,
    DK,
    INDEX,
    ITEMS,
    PANEL,
    PINS,
    RAW,
    SRC,
    TOK,
    J,
    card,
    header,
    qid,
    read,
    rows,
    sha,
)


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(TOK))


def ids(text):
    return tokenizer().encode(text, add_special_tokens=False).ids


def encode(messages):
    assert [m["role"] for m in messages] == ["system", "user"]
    assert not any("<|" in m["content"] for m in messages)
    return ids(
        "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        + "<|im_start|>assistant\n"
    )


def parse_history(s):
    before, now = s.split("### CURRENT QUESTION\n")
    assert before.startswith("### INTERACTION HISTORY\n")
    now = now.split("\n\n### MEMORY QUERIES")[0]
    before = before.removeprefix("### INTERACTION HISTORY\n").strip()
    hist = re.findall(r"(?ms)^\[(\d+)\]\n(.*?)\n时间: (\S+)\n结果: (\S+)$", before)
    assert len(hist) == 199
    assert (
        "\n\n".join(f"[{q}]\n{body}\n时间: {t}\n结果: {r}" for q, body, t, r in hist)
        == before
    )
    return now, hist


def visible(item):
    return {h.splitlines()[0][1:-1]: h for h in card(item)["可引用历史"]}


def verify_history(x, source, person):
    current, history = parse_history(source)
    assert current == header(x).removeprefix("当前题\n") and qid(x) == person["current"]
    cutoff = current.split("时间: ")[-1].splitlines()[0]
    assert cutoff == person["cutoff"]
    originals = visible(x)
    assert len(originals) == len(card(x)["可引用历史"]) and set(originals) == set(
        x["visible"]
    )
    assert set(x["good"]) == {
        q for q, h in originals.items() if h.endswith("结果: 正确")
    }
    trace = {}
    for old, h in originals.items():
        all_prior = [
            {"position": i, "time": t, "result": r}
            for i, (q, _, t, r) in enumerate(history, 1)
            if q == old and t < cutoff
        ]
        pos = [
            i
            for i, (q, body, t, r) in enumerate(history, 1)
            if h == f"[{q}]\n{body}\n时间: {t}\n结果: {r}" and t < cutoff
        ]
        assert old != person["current"] and pos and all_prior, (old, x["id"])
        assert old not in x["good"] or all(e["result"] == "正确" for e in all_prior)
        trace[old] = {"matching_positions": pos, "prior": all_prior}
    return {
        "cutoff": cutoff,
        "same_time": sum(t == cutoff for _, _, t, _ in history),
        "future": sum(t > cutoff for _, _, t, _ in history),
        "prior_same_id": sum(t < cutoff and q == qid(x) for q, _, t, _ in history),
        "visible": trace,
    }


def rank_success(x, person, pairs):
    """No reference answer or student draft is used in choosing the old problem."""

    def tags(text):
        return set(text.split("知识点: ")[-1].splitlines()[0].split(", ")) - {
            "综合与实践",
            "应用题模块",
            "应用题",
            "计算模块",
            "图形认知",
            "测量",
            "运算求解",
        }

    decision = {}
    for old, text in visible(x).items():
        if not text.endswith("结果: 正确"):
            continue
        assert old != qid(x)
        kind = "fallback"
        if old in person["eligible"] or old in person["steps"]:
            kind = pairs[old, qid(x)]["kind"]
            assert (old in person["eligible"] and kind in {"同构", "变式"}) or (
                old in person["steps"] and kind == "步骤"
            )
        score = [
            {"同构": 3, "变式": 2, "步骤": 1, "fallback": 0}[kind],
            len(tags(header(x)) & tags(text)),
            text.split("时间: ")[-1].splitlines()[0],
            int(old),
        ]
        decision[old] = {"kind": kind, "score": score}
    order = sorted(decision, key=lambda q: decision[q]["score"], reverse=True)
    return {
        "near": order[0] if order else None,
        "other": order[-1] if order else None,
        "ranks": decision,
    }


def shortened(x, old):
    c = card(x)
    prior = x["public"][1]["content"]
    teacher = x["teacher"][1]["content"]
    assert teacher.startswith(prior)
    before = json.dumps(c, ensure_ascii=False)
    assert prior.count(before) == 1
    c["可引用历史"] = [
        h if q == old else "\n".join([h.splitlines()[0], *h.splitlines()[-2:]])
        for q, h in visible(x).items()
    ]
    after = json.dumps(c, ensure_ascii=False)
    return [
        x["teacher"][0],
        {
            "role": "user",
            "content": prior.replace(before, after) + teacher[len(prior) :],
        },
    ]


# These four items mention positions known from a picture or benefit from a text-only formulation.
TEXT_STEPS = {
    "1530": ("单环上的一条边", "根据每格的边数和单环经过格点时的连接数判断"),
    "1531": ("指定格内有没有帐篷", "联合行列计数、树的位置和帐篷不得有公共点的限制"),
    "1936": ("三角形的类别", "请学生先看图中是否有相等的边和直角，再区分给出的选项"),
    "448": ("高的长度", "从图中先确认对应的底边，再用面积除以底边的长度"),
}


def cue(goal, step):
    return f"\n本题备课补充\n目标：{goal}。\n步骤：{step}。"


@lru_cache(maxsize=1)
def neutral_by_length():
    table = {}
    for goal in (
        "下一步",
        "当前题意",
        "当前的学习任务",
        "本题要解决的问题",
        "学生当前遇到的数学问题",
        "帮助学生理清这道题中想要解决的数学问题",
        "帮助学生理清这道题中到底想要解决的数学问题",
    ):
        for start in ("", "先", "请先", "先请学生", "首先请学生仔细"):
            for core in (
                "阅读题目",
                "关注题目",
                "读懂题意",
                "梳理题意",
                "想想已知条件",
                "核实已知条件和所求",
            ):
                for tail in (
                    "",
                    "，再做下一步",
                    "，再想想怎样继续",
                    "，并检查自己的思路",
                    "，然后试着提出接下来可以做什么",
                ):
                    note = cue(goal, start + core + tail)
                    table.setdefault(len(ids(note)), note)
    return table


def messages(x, rank, item):
    assert (
        item["status"] == "本轮核对相符" and not item["blocked"] and item["q"] == qid(x)
    )
    used = TEXT_STEPS.get(qid(x), (item["goal"], item["step"]))
    assert all(used)
    math = cue(*used)
    neutral = neutral_by_length()[len(ids(math))]
    msg = {
        "public": x["public"],
        "joint": x["teacher"],
        "brief": shortened(x, None),
        "other": shortened(x, rank["other"]),
        "select": shortened(x, rank["near"]),
    }
    for arm, note in [("neutral", neutral), ("math", math)]:
        msg[arm] = [
            x["teacher"][0],
            {"role": "user", "content": msg["select"][1]["content"] + note},
        ]
    assert len(encode(msg["neutral"])) == len(encode(msg["math"]))
    assert list(msg) == list(ARMS)
    return msg


def choices():
    out = {}
    for line in (SRC / "choices.psv").read_text("utf8").splitlines():
        q, pre, a, b = line.split("|")
        assert q not in out and a != b
        assert all(
            len(ids(t)) == 1 and ids(pre + t) == ids(pre) + ids(t) for t in (a, b)
        ), (q, a, b)
        out[q] = {
            "prefix": pre,
            "tokens": ids(pre),
            "yes": a,
            "no": b,
            "right": ids(a)[0],
            "wrong": ids(b)[0],
        }
    return out


def citation(tokens, allowed):
    """Follow the first [id] in the saved student trajectory. No text re-tokenization."""
    decode = tokenizer().decode
    text = decode(tokens, skip_special_tokens=True)
    m = re.search(r"\[([0-9]+)\]", text)
    if m is None:
        return {"status": "absent", "path": []}
    number = m.group(1)
    cursor = next(
        i
        for i in range(len(tokens))
        if decode(tokens[:i], skip_special_tokens=True) == text[: m.start(1)]
    )
    assert tokens[cursor : cursor + len(number)] == ids(number)
    assert all(len(ids(ch)) == 1 for ch in "0123456789]")
    if not allowed:
        return {"status": "no_success", "emitted": number, "path": []}
    # Count only number tokens. The closing bracket may be merged with punctuation.
    # If a non-final id is a strict prefix of a valid id, report that separately.
    path = []
    for offset in range(len(number)):
        eligible = sorted(
            {
                ids(old[offset])[0]
                for old in allowed
                if old.startswith(number[:offset]) and len(old) > offset
            }
        )
        if not eligible:
            break
        observed = tokens[cursor + offset]
        path.append({"index": cursor + offset, "valid": eligible, "observed": observed})
        if observed not in eligible:
            break
    assert path
    state = "allowed" if number in allowed else "outside"
    if state == "outside" and path[-1]["observed"] in path[-1]["valid"]:
        state = "length_mismatch"
    return {"status": state, "emitted": number, "path": path}


def build():
    assert __debug__
    for p, h in PINS.items():
        assert sha(p) == h, p
    fit, dev = load()
    assert (
        [x["id"] for x in fit] == read(PANEL)["fit"]
        and len(fit) == 128
        and len(dev) == 140
    )
    assert set(read(PANEL)["dev"]) == {x["id"] for x in dev}
    raw = {x["sample_id"]: x["messages"][1]["content"] for x in rows(RAW)}
    idx = {x["sample_id"]: x for x in rows(INDEX / "train420.jsonl")}
    assert (
        len(raw) == len(idx) == 420
        and raw.keys() == idx.keys()
        and set(read(PANEL)["fit"]) <= raw.keys()
    )
    assert not {x.split("|")[0] for x in raw} & {x["id"].split("|")[0] for x in dev}
    assert not {x["current"] for x in idx.values()} & {qid(x) for x in dev}
    assert len({x["id"].split("|")[0] for x in fit}) == 128
    items = {x["q"]: x for x in rows(ITEMS)}
    pairs = {(x["old"], x["current"]): x for x in rows(INDEX / "pairs.jsonl")}
    paired = choices()
    assert paired.keys() == {qid(x) for x in fit}
    source = rows(J / "payload/fit.jsonl")
    rollouts = rows(J / "result/rollouts.jsonl")
    generation = read(DK / "draft01/result/done.json")
    assert (
        generation["teacher"] == BASE
        and generation["steps"] == 0
        and generation["seed"] == 42
    )
    drafts = rows(DK / "draft01/result/draft.jsonl")
    output = []
    for x, old, draft, roll in zip(fit, source, drafts, rollouts, strict=True):
        sid = x["id"]
        assert sid == draft["id"] == old["id"] == roll["id"]
        assert old == {
            k: x[k] for k in ["id", "prediction", "public", "teacher", "content"]
        }
        assert encode(x["public"]) == roll["prompt"] == draft["prompt"]
        assert encode(x["teacher"]) == roll["teacher"]
        assert 1 <= len(draft["tokens"]) <= 192
        assert (
            tokenizer().decode(draft["tokens"], skip_special_tokens=True)
            == draft["content"]
        )
        history = verify_history(x, raw[sid], idx[sid])
        rank = rank_success(x, idx[sid], pairs)
        prompt = messages(x, rank, items[qid(x)])
        entry = {
            "id": sid,
            "current": qid(x),
            "cluster": items[qid(x)]["cluster"],
            "image": bool(items[qid(x)]["images"]),
            "rank": rank,
            "strict": history,
            "messages": prompt,
            "trajectory": draft["tokens"],
            "allowed": x["good"],
            "choice": paired[qid(x)],
            "citation": citation(draft["tokens"], x["good"]),
        }
        entry["lengths"] = {k: len(encode(v)) for k, v in prompt.items()}
        assert (
            max(entry["lengths"].values())
            + max(192, len(entry["choice"]["tokens"]) + 1)
            <= 32768
        )
        output.append(entry)
    assert all(
        encode(x["public"]) == r["prompt"]
        and r["id"] == x["id"]
        and x["prediction"] == r["prediction"]
        for x, r in zip(dev, rows(J / "result/responses.jsonl"), strict=True)
    )
    stats = {
        "fit": len(fit),
        "dev": len(dev),
        "qids": len(paired),
        "clusters": len({x["cluster"] for x in output}),
        "images": sum(x["image"] for x in output),
        "distinct_olds": sum(x["rank"]["near"] != x["rank"]["other"] for x in output),
        "selected_kind": dict(
            Counter(
                x["rank"]["ranks"].get(x["rank"]["near"], {}).get("kind", "none")
                for x in output
            )
        ),
        "draft_status": dict(Counter(x["citation"]["status"] for x in output)),
        "distinct_prompt_counts": dict(
            Counter(
                str(len({msg[1]["content"] for msg in x["messages"].values()}))
                for x in output
            )
        ),
        "mean_tokens": {k: mean(x["lengths"][k] for x in output) for k in ARMS},
        "same_time": sum(x["strict"]["same_time"] for x in output),
        "future": sum(x["strict"]["future"] for x in output),
        "prior_same_id": sum(x["strict"]["prior_same_id"] for x in output),
        "prior_records": sum(len(x["strict"]["visible"]) for x in output),
    }
    return output, source, dev, stats
