"""Extract verified CE targets and strip arm, person, acceptance and loss metadata."""

import hashlib
import json
import math
import random
import zipfile
from collections import Counter

from tokenizers import Tokenizer

from ..dk_teacher128 import BASE, card, dump, header, lines, qid, read, rows, sha
from .__main__ import JOBS, JOINT, OLD, PANEL, TOK, preflight

EOS = 151645


def key(*args):
    return hashlib.sha256(
        json.dumps(args, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    ).hexdigest()


def prompt(tok, msg):
    assert [m["role"] for m in msg] == ["system", "user"]
    text = (
        "".join(
            "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
            for m in msg
        )
        + "<|im_start|>assistant\n"
    )
    return tok.encode(text, add_special_tokens=False).ids


def statement(x):
    s = header(x)
    assert s.startswith("当前题\n[" + qid(x) + "]\n") and s.count("\n知识点: ") == 1
    return "\n".join(s.splitlines()[2:]).split("\n知识点: ")[0].strip()


def arm(k, d, tok):
    p = d / "payload"
    r = d / "result"
    spec = read(p / "bind.json")
    receipt = read(d / "returned.json")
    v = read(d / "verified.json")
    run = read(r / "done.json")
    assert receipt["exit"] == 0 and all(
        receipt["files"]["result/" + f] == sha(r / f)
        for f in ("done.json", "rollouts.jsonl", "steps.jsonl")
    )
    for f in ("fit.jsonl", "code.zip", "learn.py", "gpu.py"):
        assert spec["sha"][f] == sha(p / f)
    assert (
        spec["arm"] == v["arm"] == run["arm"] == k
        and not spec["smoke"]
        and not run["smoke"]
    )
    assert (
        run["steps"] == v["steps"] == 32
        and run["seed"] == 42
        and run["teacher"] == BASE
    )
    fit = rows(p / "fit.jsonl")
    logs = rows(r / "rollouts.jsonl")
    trace = rows(r / "steps.jsonl")
    assert [x["id"] for x in fit] == [x["id"] for x in logs] == read(PANEL)["fit"]
    assert (
        len(fit) == len({x["id"].split("|")[0] for x in fit}) == 128
        and len(trace) == 32
    )
    joint = k in ("a", "b")
    if joint:
        assert spec["teacher"] == BASE and spec["deterministic"] and run["reload"]
        assert v["ce_nonzero"] == v["ce"] and v["l2"] > 0
    else:
        assert spec["parent"] == BASE
    ce_count = direct_count = 0
    minimum = float("inf")
    for j, s in enumerate(trace):
        assert (
            s["batch"] == j + 1
            and s["active_groups"] == 4
            and s["base_equal"]
            and s["updated"]
        )
        assert s["grad"] > 0 and s["logit_delta"] > 0
        assert s["tokens"] == sum(len(o["tokens"]) for o in logs[4 * j : 4 * j + 4])
        assert (
            len(s["direct_grad"]) == len(logs[4 * j]["tokens"])
            and max(s["direct_grad"]) > 0
        )
    for i, (x, y) in enumerate(zip(fit, logs, strict=True)):
        assert x["id"] == y["id"] and y["prompt"] == prompt(tok, x["public"])
        text = x["content"]
        actual = y["gold"] if joint else y["tokens"]
        expected = tok.encode(text, add_special_tokens=False).ids + [EOS]
        assert (
            actual == expected
            and actual.count(EOS) == 1
            and len(y["prompt"]) + len(actual) <= 32768
        )
        assert (
            tok.decode(actual[:-1], skip_special_tokens=False) == text and text.strip()
        )
        ce_count += len(actual)
        if joint:
            assert y["keep"] == [1] * len(actual) and len(y["ce_gradient"]) == len(
                actual
            )
            assert (
                y["weight"] in (0.5, 0.5 + 2**-25)
                and y["loss"] == y["ce"] + y["kl"] * y["weight"]
            )
            cg = y["ce_gradient"]
        else:
            assert (
                "teacher" not in x
                and "gold" not in y
                and y["response"] == text + "<|im_end|>"
            )
            cg = trace[i // 4]["direct_grad"] if i % 4 == 0 else []
        if cg:
            assert len(cg) == len(actual) and all(
                vv > 0 and math.isfinite(vv) for vv in cg
            )
            minimum = min(minimum, min(cg))
            direct_count += len(cg)
    if joint:
        assert direct_count == ce_count == v["ce"]
    return fit, dict(
        label_field="gold" if joint else "tokens",
        n=128,
        ce=ce_count,
        eos=128,
        direct_people=128 if joint else 32,
        direct_positions=direct_count,
        min_norm=minimum,
        steps=len(trace),
        seed=run["seed"],
        target_hash=key([(x["id"], x["content"]) for x in fit]),
        grad_min=min(s["grad"] for s in trace),
        grad_max=max(s["grad"] for s in trace),
        source=sha(p / "fit.jsonl"),
        rollouts=sha(r / "rollouts.jsonl"),
        returned=sha(d / "returned.json"),
    )


def build():
    pin = preflight()
    tk = Tokenizer.from_file(str(TOK))
    assert tk.token_to_id("<|im_end|>") == EOS
    zips = {sha(p / "payload/code.zip") for p in JOBS.values()}
    assert len(zips) == 1
    with zipfile.ZipFile(JOBS["continue"] / "payload/code.zip") as z:
        train = z.read("scripts/experiments/study_cards/plan_a/train.py").decode()
        model = z.read("scripts/experiments/study_cards/content_opsd.py").decode()
        assert (
            "prompt + response[:-1]" in model
            and "logits_to_keep=len(response)" in model
        )
        assert (
            "cross_entropy(x.float(), y)" in train
            and 'record["tokens"]' in train
            and 'if arm in ("sft", "sft420")' in train
        )
    groups = {}
    audit = {}
    for k, p in JOBS.items():
        groups[k], audit[k] = arm(k, p, tk)
    for a, b in (("continue", "a"), ("demo", "b")):
        assert (
            audit[a]["target_hash"] == audit[b]["target_hash"]
            and audit[a]["ce"] == audit[b]["ce"]
        )
    assert sha(OLD / "demo_source.jsonl") == sha(JOINT / "sources.jsonl")
    source = rows(OLD / "demo_source.jsonl")
    questions = {}
    anon = {}
    mapping = []
    allmarks = []
    for i, (a, b, c, d, s) in enumerate(
        zip(
            groups["continue"],
            groups["demo"],
            groups["a"],
            groups["b"],
            source,
            strict=True,
        )
    ):
        assert i == s["i"] and a["id"] == b["id"] == c["id"] == d["id"] == s["id"]
        assert all(a[k] == b[k] == c[k] == d[k] for k in ("public", "prediction"))
        assert (
            a["content"] == c["content"]
            and b["content"] == d["content"]
            and c["teacher"] == d["teacher"]
        )
        changed = a["content"] != b["content"]
        assert changed == s["used"] == (s["reason"] == "stop") and s["reason"] in (
            "stop",
            "length",
        )
        if changed:
            assert b["content"] == s["text"]
        q = qid(a)
        task = statement(a)
        text = "image_" not in header(a)
        cutoff = header(a).split("时间: ")[-1].splitlines()[0]
        assert all(
            h.split("时间: ")[-1].splitlines()[0] < cutoff
            and h.splitlines()[0] != "[" + q + "]"
            for h in card(a)["可引用历史"]
        )
        assert q not in questions or questions[q] == task
        questions[q] = task
        z = dict(
            i=i + 1,
            id=a["id"],
            q=q,
            text_only=text,
            replaced=changed,
            reason=s["reason"],
            public=key(a["public"]),
            frozen_input=key(c["teacher"]),
            step=i // 4 + 1,
        )
        for side, x in (("old", a), ("new", b)):
            target = x["content"]
            ident = key(q, target)
            z[side] = dict(
                key=ident,
                text=target,
                tokens_with_eos=len(tk.encode(target, add_special_tokens=False).ids)
                + 1,
            )
            if text:
                assert ident not in anon or anon[ident] == (q, target)
                anon[ident] = (q, target)
        mapping.append(z)
    assert len(mapping) == 128 and sum(x["replaced"] for x in mapping) == 115
    assert (
        sum(x["text_only"] for x in mapping) == 82
        and sum(x["replaced"] and x["text_only"] for x in mapping) == 73
    )
    assert len(questions) == 57
    rng = random.Random(pin["seed"])
    qids = sorted({q for q, t in anon.values()})
    rng.shuffle(qids)
    assert len(qids) == 37
    aliases = {q: "T%02d" % (j + 1) for j, q in enumerate(qids)}
    for k in mapping:
        k["question"] = aliases.get(k["q"])
    exam = {aliases[q]: questions[q] for q in qids}
    keys = sorted(anon)
    rng.shuffle(keys)
    keys.sort(key=lambda k: aliases[anon[k][0]])
    for j, h in enumerate(keys, 1):
        q, target = anon[h]
        allmarks.append(
            dict(j=j, question=aliases[q], statement=questions[q], text=target)
        )
    for x in mapping:
        for side in ("old", "new"):
            x[side]["j"] = keys.index(x[side]["key"]) + 1 if x["text_only"] else None
        assert x["replaced"] == (x["old"]["text"] != x["new"]["text"])
    metadata = dict(
        n=128,
        questions=len(questions),
        anonymous_questions=len(qids),
        drafts=164,
        unique=len(allmarks),
        arms=audit,
        judgment=pin["judgment"],
        seed=pin["seed"],
        api=0,
        steps=0,
        levels=dict(
            Counter(
                ("text" if x["text_only"] else "image")
                + ("_replaced" if x["replaced"] else "_fallback")
                for x in mapping
            )
        ),
    )
    return exam, allmarks, mapping, metadata


def deck(dest):
    exam, blind, mapping, meta = build()
    dump(dest / "questions.json", exam)
    lines(dest / "deck.jsonl", blind)
    lines(dest / "bindings.jsonl", mapping)
    meta["sha"] = sha(dest / "deck.jsonl")
    meta["evidence"] = sha(dest / "bindings.jsonl")
    dump(dest / "manifest.json", meta)
    print(
        "questions",
        len(exam),
        "drafts",
        meta["drafts"],
        "unique",
        meta["unique"],
        "levels",
        meta["levels"],
    )
    print("target positions", {k: v["ce"] for k, v in meta["arms"].items()})
