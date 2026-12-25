"""Offline trace of three deployed writing policies plus continued SFT. No grader calls."""

import hashlib, tarfile, sys, re, json
from datetime import datetime
from collections import Counter, defaultdict
from itertools import combinations
from . import *
from ...study_cards.grounded_opd.panel import make
from ..common import tokenizer

Q = re.compile(r"\[(\d+)\]")
HIT = re.compile(
    r"(?:题目|题)?(?:中|里|上|的时候|时)?(?:你)?(?:做得|表现得)(?:非常|特别|真|很|挺|相当)?(?:棒|好|不错)"
)


def facts(p):
    now, rest = p[1]["content"].split("学情记录\n")
    old = json.loads(rest.split("\n预测诊断：")[0])["可引用历史"]
    by = defaultdict(set)
    for h in old:
        assert datetime.fromisoformat(
            h.split("时间: ")[-1].splitlines()[0]
        ) < datetime.fromisoformat(now.split("时间: ")[-1].splitlines()[0])
        by[h.splitlines()[0][1:-1]].add(h.endswith("结果: 正确"))
    return (
        now.splitlines()[1][1:-1],
        {
            q: "mixed" if len(a) > 1 else ("ok" if True in a else "wrong")
            for q, a in by.items()
        },
        old,
    )


def trace(p, body):
    cur, by, _ = facts(p)
    refs = [
        (m.group(1), by.get(m.group(1), "absent"))
        for m in Q.finditer(body)
        if m.group(1) != cur
    ]
    lead = re.split("[。！？!?\\n]", body)[0]
    praise = []
    claim = []
    for m in Q.finditer(lead):
        q = m.group(1)
        if q == cur:
            continue
        before = lead[: m.start()]
        after = lead[m.end() :]
        if re.search(r"没|并非|不是|不曾|虽然|但是", before[-10:]):
            continue
        if HIT.match(after):
            praise.append((q, by.get(q, "absent")))
        if re.search(r"(做对|答对|做正确)(?:了|的)?(?:那道题?)?$", before) or re.match(
            r"(?:这道|那道)?(?:题目|题)?(?:你)?(?:做对了|答对了)", after
        ):
            claim.append((q, by.get(q, "absent")))
    return dict(
        q=cur,
        card=by,
        refs=refs,
        praise=praise,
        explicit=claim,
        phrase="非常棒" in body,
        early="非常棒" in body[:50],
        hello="小同学" in body,
        lead=lead,
    )


def spans(body):
    enc = tokenizer().encode(body, add_special_tokens=False)
    return [
        [i + 1 for i, (a, b) in enumerate(enc.offsets) if a < m.end() and b > m.start()]
        for m in re.finditer("非常棒", body)
    ]


def report(xs):
    return dict(
        n=len(xs),
        **{
            k: sum(bool(x[k]) for x in xs)
            for k in ["phrase", "early", "hello", "refs", "praise", "explicit"]
        },
        no_correct=sum("ok" not in x["card"].values() for x in xs),
        phrase_no_correct=sum(
            x["phrase"] and "ok" not in x["card"].values() for x in xs
        ),
        **{
            k + "_" + v: sum(any(b == v for _, b in x[k]) for x in xs)
            for k in ["refs", "praise", "explicit"]
            for v in ["absent", "wrong", "ok", "mixed"]
        },
    )


def verify(f, c):
    with tarfile.open(f.parent / "train.tgz") as tar:
        for entry, digest in [
            ("grounded_opd/run.py" if f == PARENT else "plan_a/train.py", c["entry"]),
            ("content_opsd.py", c["code"]["content_opsd.py"]),
            ("bridge_opd.py", c["code"]["bridge_opd.py"]),
        ] + ([("plan_a/warm.py", c["warm_entry"])] if f != SFT else []):
            b = tar.extractfile("scripts/experiments/study_cards/" + entry).read()
            assert hashlib.sha256(b).hexdigest() == digest, entry
    g = read(f / "generate/config.json")
    assert g["adapter_sha256"] == sha(f / "adapter/adapter_model.safetensors")
    assert (g["greedy"], g["max_new_tokens"], g["batch_size"]) == (True, 192, 4)
    if f != SFT:
        assert c["parent"] == sha(SFT / "adapter/adapter_model.safetensors")
    assert c["seed"] == 42 and c["lr"] == 5e-5 and c["batch"] == 4
    if f in (PARENT, EPI):
        assert c["weights"] == [3, 1] and c["first"] == 8
    steps = rows(f / "steps.jsonl")
    assert len(steps) == 105 and all(
        x["base_equal"] and x["updated"] and x["grad"] > 0 and x["logit_delta"] > 0
        for x in steps
    )
    rc = read(f / "receipt.json")
    assert len(rc["norms"]) == 196 and all(
        x["frobenius"] > 0 for x in rc["norms"].values()
    )
    return dict(
        adapter=g["adapter_sha256"],
        entry=c["entry"],
        base=c["base"],
        update=len(steps),
        min_grad=min(x["grad"] for x in steps),
        frozen=105,
        changed=196,
    )


def run(out):
    out.mkdir(exist_ok=False)
    gold = rows(PANEL / "sft420.jsonl")
    notes = rows(PANEL / "neutral420.jsonl")
    dev = rows(PANEL / "dev.jsonl")
    assert sha(PANEL / "manifest.json") == read(SFT / "config.json")["pin"]
    for k, h in read(PANEL / "manifest.json")["hashes"].items():
        assert sha(PANEL / (k + ".jsonl")) == h
    pack = BASE / "gold_split_20261120"
    assert (
        sha(pack / "development/prompts.jsonl")
        == read(pack / "split_manifest.json")["files"]["development/prompts.jsonl"]
    )
    raw = {
        x["sample_id"]: x["messages"][1]["content"]
        for x in rows(pack / "development/prompts.jsonl")
    }
    assert len(raw) == 140 and not {x["id"].split("|")[0] for x in gold} & {
        k.split("|")[0] for k in raw
    }
    for x in dev:
        p = x["public"]
        q, _, old = facts(p)
        past, now = raw[x["id"]].split("### CURRENT QUESTION\n")
        assert (
            all(s in past for s in old)
            and p[1]["content"].split("学情记录\n")[0][4:].strip()
            == now.split("\n\n### MEMORY QUERIES")[0].strip()
        )
    ans = {"gold": report([trace(x["public"], x["content"]) for x in gold])}
    nums = Counter()
    for j, (x, n) in enumerate(zip(gold, notes, strict=True)):
        t = trace(x["public"], x["content"])
        y = n["teacher"][1]["content"].split("教师备课（不照抄）")[-1]
        force = re.search("先从孩子之前做对的\\[(\\d+)\\]", y)
        nums["force" if force else "avoid" if "绝不提过去" in y else "other"] += 1
        if force:
            nums["bad_forced"] += int(t["card"].get(force[1]) != "ok")
        nums["epi_note_phrase"] += int("非常棒" in y)
        nums["joint_demo_phrase"] += int(
            "非常棒"
            in make(x, n)["teacher"][1]["content"].split("教学示范中可参考的片段")[-1]
        )
        line(
            out / "targets.jsonl",
            dict(
                idx=j,
                **t,
                positions=spans(x["content"]),
                forced=force[1] if force else None,
            ),
        )
    ans["privileged"] = nums
    for tag, f in [
        ("SFT", SFT),
        ("continued", EPI.parent / "sft420"),
        ("EPI", EPI),
        ("joint", PARENT),
    ]:
        cfg = read(f / "config.json")
        info = verify(f, cfg)
        roll = rows(f / "rollouts.jsonl")
        zz = []
        places = []
        direct = []
        assert len(roll) == 420
        for j, (r, x, n) in enumerate(zip(roll, gold, notes, strict=True)):
            assert r["prompt"] == prompt(x["public"]) and r["id"] == x["id"]
            g = encode(x["content"]) + [151645]
            if tag in ("SFT", "continued"):
                assert r["tokens"] == g
            else:
                teacher = n if f == EPI else make(x, n)
                assert r["teacher"] == prompt(teacher["teacher"])
                if f == PARENT:
                    assert r["gold"] == g
            text = decode(r["tokens"]).removesuffix("<|im_end|>")
            if f == PARENT:
                for pp in spans(x["content"]):
                    direct.extend(r["ce_gradient"][pos - 1] for pos in pp)
            rec = trace(x["public"], text)
            zz.append(rec)
            if rec["phrase"]:
                # Generated ids need not be canonical on re-encoding. Locate the first byte via the actual prefix.
                for m in re.finditer("非常棒", text):
                    places.append(
                        next(
                            i
                            for i in range(1, len(r["tokens"]) + 1)
                            if len(decode(r["tokens"][:i]).rstrip("\ufffd")) > m.start()
                        )
                    )
        info.update(
            training=report(zz),
            at_1_8=sum(x <= 8 for x in places),
            first_position=min(places, default=None),
            unended=sum(x["tokens"][-1] != 151645 for x in roll),
            joint_direct_positive=sum(t > 0 for t in direct),
            joint_positions=len(direct),
        )
        vals = []
        for j, (r, x) in enumerate(
            zip(rows(f / "generate/responses.jsonl"), dev, strict=True)
        ):
            assert (
                r["id"] == x["id"]
                and r["prompt"] == prompt(x["public"])
                and r["prediction"] == x["prediction"]
            )
            assert (
                decode(r["tokens"]).removesuffix("<|im_end|>").strip()
                == r["content"].strip()
            )
            v = dict(
                idx=j, prediction=x["prediction"], **trace(x["public"], r["content"])
            )
            vals.append(v)
            line(out / (tag + ".jsonl"), dict(**v, body=r["content"]))
        pairs = []
        for a, b in combinations(vals, 2):
            if (a["q"], a["prediction"]) != (b["q"], b["prediction"]):
                continue
            for o in set(a["card"]) & set(b["card"]):
                if {a["card"][o], b["card"][o]} != {"wrong", "ok"}:
                    continue

                def has(x):
                    return any(q == o for q, _ in x["praise"])

                pairs.append(
                    dict(
                        arm=tag,
                        i=a["idx"],
                        j=b["idx"],
                        q=a["q"],
                        old=o,
                        both=has(a) and has(b),
                        ok=has(a if a["card"][o] == "ok" else b),
                        wrong=has(b if a["card"][o] == "ok" else a),
                    )
                )
        for r in pairs:
            line(out / "pairs.jsonl", r)
        info.update(
            dev=report(vals),
            same_q_diagnosis_old=dict(
                n=len(pairs),
                **{k: sum(v[k] for v in pairs) for k in ("both", "ok", "wrong")},
            ),
        )
        ans[tag] = info
        dump(out / (tag + ".json"), info)
    dump(out / "audit.json", ans)
    print({k: v.get("dev", v) for k, v in ans.items()})


if __name__ == "__main__":
    run(OUT / sys.argv[1])
