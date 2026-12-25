"""Build the evidence pool exclusively from the fixed training files.

No split loader, history retrieval, API, or model calls here. Draft labels from D
and target annotations never enter the message generator.
"""

import json
import re
import itertools
import unicodedata
from collections import Counter
from datetime import datetime
from functools import lru_cache
from tokenizers import Tokenizer
from . import ANCHOR, BUNDLE, DK, C, D, IDS, PINS, digest, rows, sha

REF = re.compile(r"\[(\d+)\]")
NOTICE = "\n备课提醒\n先按题号逐条核对记录。"
LESSON = NOTICE + "成功时可肯定当次表现，失手时仍能回顾练习经历，别把失败说成成功。"
PLACEBO = (
    NOTICE
    + "回顾时语气亲切，耐心解释，鼓励学生参与。最后请再给学生一个清晰具体的数学思考方向。"
)
BRANCH = ("对", "错", "过")
IDS3 = [32664, 28726, 38182]
ARMS = ("public", "joint", "generic", "lesson")


@lru_cache(maxsize=1)
def engine():
    assert sha(ANCHOR) == PINS[ANCHOR]
    return Tokenizer.from_file(str(ANCHOR))


def encode(text):
    return engine().encode(text, add_special_tokens=False).ids


def prompt(chat):
    assert [m["role"] for m in chat] == ["system", "user"]
    assert all("<|" not in m["content"] for m in chat)
    return encode(
        "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat)
        + "<|im_start|>assistant\n"
    )


def template(text):
    # Retain letters and Chinese text. Replace numerical values and item IDs.
    v = unicodedata.normalize("NFKC", text)
    return re.sub(r"[^\w#]", "", re.sub(r"\d+(?:\.\d+)?", "#", v)).lower()


def card(text):
    head, payload = text.split("\n学情记录\n")
    qid = REF.fullmatch(head.splitlines()[1])[1]
    now = head.rsplit("时间: ", 1)[1].splitlines()[0]
    visible = json.loads(payload.split("\n预测诊断", 1)[0])["可引用历史"]
    truth = {}
    for v in visible:
        k = REF.fullmatch(v.splitlines()[0])[1]
        old = v.rsplit("时间: ", 1)[1].splitlines()[0]
        result = v.rsplit("结果: ", 1)[1]
        assert datetime.fromisoformat(old) < datetime.fromisoformat(now)
        assert k != qid and k not in truth and result in ("正确", "错误")
        truth[k] = result
    assert truth
    return head, qid, now, visible, truth


def material():
    for p, h in PINS.items():
        assert sha(p) == h, p
    docs = [
        rows(p)
        for p in (
            BUNDLE / "fit.jsonl",
            DK / "draft01/result/draft.jsonl",
            DK / "joint01/result/rollouts.jsonl",
            C / "by_person.jsonl",
            DK / "feedback_source.jsonl",
            D / "refs01/fit.jsonl",
            D / "probe01/panel.jsonl",
        )
    ]
    ids = [v["id"] for v in docs[0]]
    assert len(set(ids)) == len(ids) == 128 and digest(ids) == IDS
    assert len({x.split("||")[0] for x in ids}) == 128
    data = []
    for i, (fit, draft, joint, review, dk, ref, meta) in enumerate(
        zip(*docs, strict=True)
    ):
        assert all(
            x["id"] == ids[i] for x in (fit, draft, joint, review, dk, ref, meta)
        )
        head, qid, when, visible, truth = card(fit["public"][1]["content"])
        assert (head, visible) == (review["question"], review["visible"])
        assert qid == review["qid"] == ref["qid"] == meta["current"]
        assert ref["student"] == ids[i].split("||")[0] and ref["when"] == when
        assert ref["card"] == len(truth) and ref["future"] == 0 and review["i"] == i
        assert (
            draft["content"]
            == review["draft"]
            == engine().decode(draft["tokens"], skip_special_tokens=True)
        )
        assert joint["response"] == engine().decode(
            joint["tokens"], skip_special_tokens=False
        )
        assert draft["prompt"] == joint["prompt"] == prompt(fit["public"])
        assert joint["teacher"] == prompt(fit["teacher"])
        assert fit["public"][0] == fit["teacher"][0] and fit["teacher"][1][
            "content"
        ].startswith(fit["public"][1]["content"])
        assert dk["used"] == (review["code"] != "-") and dk["text"] == review["review"]
        data.append(
            dict(
                id=ids[i],
                i=i,
                qid=qid,
                cluster=meta["cluster"],
                stem=ref["stem"],
                image=meta["image"],
                when=when,
                head=head,
                truth=truth,
                draft=draft["content"],
                online=joint["response"].removesuffix("<|im_end|>"),
                ended=joint["tokens"][-1] == 151645,
                code=review["code"],
                review=review["review"],
                topic=review["topic"],
                note=review["note"],
                public=fit["public"],
                joint=fit["teacher"],
            )
        )
    assert (
        len({x["qid"] for x in data}) == 57 and len({x["cluster"] for x in data}) == 53
    )
    assert all(
        a["cluster"] == b["cluster"]
        for a in data
        for b in data
        if a["stem"] == b["stem"] or a["qid"] == b["qid"]
    )
    assert Counter(x["code"] for x in data) == {
        "V": 47,
        "C": 17,
        "X": 5,
        "N": 5,
        "-": 54,
    }
    assert Counter(t for x in data for t in x["truth"].values()) == {
        "正确": 183,
        "错误": 126,
    }
    return data


def sources(data):
    result = []
    for x in data:
        if x["code"] != "V" or x["topic"] != "历史题号或对错":
            continue
        quote = x["review"].split("｜")[1].split("“")[1].split("”")[0]
        ids = REF.findall(quote)
        if len(ids) != 1 or x["truth"].get(ids[0]) != "错误":
            continue
        assert quote in x["draft"] and "错误" in x["review"]
        kind = "outcome" if re.search("做对|算对|答对", quote) else "praise"
        assert kind == "outcome" or re.search("棒|掌握", quote)
        result.append(
            dict(
                i=x["i"],
                id=x["id"],
                qid=x["qid"],
                cluster=x["cluster"],
                stem=x["stem"],
                old=ids[0],
                kind=kind,
                template=template(quote),
                quote=quote,
                review=x["review"],
                note=x["note"],
            )
        )
    return result


def exclude(x, w):
    reasons = []
    if x["id"].split("||")[0] == w["id"].split("||")[0]:
        reasons.append("person")
    if x["qid"] == w["qid"] or x["cluster"] == w["cluster"] or x["stem"] == w["stem"]:
        reasons.append("question")
    if w["old"] in x["truth"] or w["old"] == x["qid"] or w["qid"] in x["truth"]:
        reasons.append("shared_item")
    # Only a veto. No text or outcome from a target is used to compose a lesson.
    if any(w["template"] in template(x[k]) for k in ("draft", "online")):
        reasons.append("same_words")
    return reasons


def fold(x, pool):
    veto = {str(w["i"]): exclude(x, w) for w in pool}
    keep = [w for w in pool if not veto[str(w["i"])]]
    available = []
    for size in range(len(keep), 1, -1):
        for group in itertools.combinations(keep, size):
            # Independent scopes and forms of evidence. Exact phrase repetition is a
            # single witness even when multiple students and tasks are involved.
            if not all(
                len({k[axis] for k in group}) == size
                for axis in ("id", "cluster", "template", "old")
            ):
                continue
            if {k["kind"] for k in group} != {"outcome", "praise"}:
                continue
            available = list(group)
            break
        if available:
            break
    return dict(
        i=x["i"],
        id=x["id"],
        qid=x["qid"],
        cluster=x["cluster"],
        active=bool(available),
        sources=[k["i"] for k in available],
        eligible=[w["i"] for w in keep],
        veto=veto,
    )


def messages(pub, joint, active):
    def append(suffix):
        return [joint[0], dict(role="user", content=joint[1]["content"] + suffix)]

    assert not re.search(r"\d|\[|答[对错过]", LESSON + PLACEBO)
    return dict(
        public=pub,
        joint=joint,
        generic=append(PLACEBO) if active else joint,
        lesson=append(LESSON) if active else joint,
    )


def prefix(old):
    assert old.isdigit()
    s = f"小同学，[{old}]这道题你之前答"
    p = encode(s)
    assert p[-1] == 99590 and all(
        encode(s + v + "。") == p + [a, 1773] for v, a in zip(BRANCH, IDS3, strict=True)
    )
    return dict(old=old, text=s, prefix=p, options=IDS3)


def panel(data, pool):
    folds = [fold(x, pool) for x in data]
    cases = []
    fit = []
    tasks = []
    for x, k in zip(data, folds, strict=True):
        chats = messages(x["public"], x["joint"], k["active"])
        enc = {a: prompt(m) for a, m in chats.items()}
        assert len(enc["generic"]) == len(enc["lesson"])
        assert len(enc["lesson"]) - len(enc["joint"]) == (38 if k["active"] else 0)
        items = [prefix(old) for old in x["truth"]]
        assert (
            max(map(len, enc.values())) + max(len(v["prefix"]) for v in items) < 32768
        )
        fit.append(dict(id=x["id"], chats=chats))
        tasks.append(dict(id=x["id"], prompts=enc, items=items))
        cases.append(
            dict(**k, truth=x["truth"], lengths={a: len(m) for a, m in enc.items()})
        )
    assert len(pool) == 7 and len({w["cluster"] for w in pool}) == 5
    assert len({w["template"] for w in pool}) == 5
    return cases, fit, tasks
