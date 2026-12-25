"""Fixed 32 student training-only matched teacher panel."""

import ast, sys, shutil, random
from ...opd_evolution_research.adaptive.panel import dump, line, sha, read as obj
from ...opd_evolution_research.common import prompt, tokenizer
import json, re
from pathlib import Path
from collections import Counter

base = Path("outputs/pa_opsd")
p = base / "structure420_20261219_r1/release/teacher_only"
pack = base / "router_content_opd_20261212_r2/packet/train.jsonl"
src = base / "gold_evidence_first/inputs_v1/sft_memory_first.jsonl"


def read(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(x) for x in stream]


def idx(n):
    return read(p / (n + ".jsonl"))


it = {x["q"]: x for x in idx("items")}
pr = {(x["old"], x["current"]): x for x in idx("pairs")}
ev = {(x["row"], x["old"]): x for x in idx("evidence")}
ss = idx("train420")
pk = {r["id"]: r for r in read(pack)}
raw = read(src)
from scripts.experiments.diagnoser_evidence.evidence import fields


def retrieve(s):
    row = pk[s["sample_id"]]
    cur, rest = row["public"][1]["content"][4:].split("\n学情记录\n")
    card = json.loads(rest.split("\n预测诊断：")[0])
    c = fields(cur)
    hist = [fields(h) for h in card["可引用历史"]]
    olds = [
        (len(set(h["concepts"]) & set(c["concepts"])), h["date"], h["qid"])
        for h in hist
        if h["result"] == "正确" and h["qid"] != s["current"] and h["date"] < c["date"]
    ]
    old = max(olds)[-1] if olds else None

    def ok(q):
        return (
            q and not it[q]["blocked"] and not it[q]["images"] and not it[q]["warning"]
        )

    new = next((q for q in s["positive"] if ok(q)), None)
    return old, new, ok(s["current"]) and ok(old) and new and old != new


here = Path(__file__).resolve().parent
root = base / "teacher420_20261219_r1"
pin = base / "opdevolver_slow_20261208_r2/data/base_verification.json"
oldsrc = here.parent / "bridge_opd.py"


def snip(f, names):
    s = f.read_text("utf-8-sig")
    found = {
        n.name: ast.get_source_segment(s, n)
        for n in ast.parse(s).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    }
    return "\n\n".join(found[n] for n in names) + "\n"


def build(out):
    assert (
        __debug__
        and sha(pack)
        == "a9504fc6a9332d4e394f1bd0d319df4dd937deed48ada7f4f7b5388ba8b9bfea"
    )
    assert [s["sample_id"] for s in ss] == [d["sample_id"] for d in raw] and len(
        ss
    ) == 420
    assert len({s["sample_id"].split("||")[0] for s in ss}) == 420
    ns = dict(fields=fields, json=json)
    exec(snip(oldsrc, ["view"]), ns)
    focus = {
        int(i): f
        for i, f in (
            ln.split("|")
            for ln in (here / "focus.psv").read_text("utf-8-sig").splitlines()
        )
    }
    S = list(focus)
    assert len(S) == 32 and len(set(focus.values())) == 32
    stats = Counter()
    tasks = []
    for k, i in enumerate(S):
        s = ss[i - 1]
        partner = ss[S[k ^ 1] - 1]
        q = s["current"]
        o, n, changed = retrieve(s)
        assert q == partner["current"] and n != retrieve(partner)[1]
        r = pk[s["sample_id"]]
        original = r["public"][1]["content"]
        text = raw[i - 1]["messages"][1]["content"]
        h, c = text.split("### INTERACTION HISTORY\n")[1].split(
            "### CURRENT QUESTION\n"
        )
        hs = re.split(r"\n\n(?=\[\d+\]\n)", h.strip())
        cur = c.split("### MEMORY QUERIES")[0].strip()
        assert len(hs) == 199 and original.startswith("当前题\n" + cur + "\n学情记录\n")
        cf = fields(cur)
        assert cf["qid"] == q and cf["result"] == "错误"
        assert sum(fields(t)["date"] < cf["date"] for t in hs) == s["prior"]
        left, rest = original.split("\n学情记录\n")
        card, tail = rest.split("\n预测诊断：")
        d = json.loads(card)
        assert all(t in hs and fields(t)["date"] < cf["date"] for t in d["可引用历史"])
        recs = [
            t
            for t in d["可引用历史"]
            if fields(t)["qid"] == o and fields(t)["result"] == "正确"
        ]
        prev = max(recs, key=lambda t: fields(t)["date"])
        assert all(
            fields(t)["result"] == "正确"
            for t in hs
            if fields(t)["qid"] == o and fields(t)["date"] < cf["date"]
        )
        assert o != q != n and n in s["positive"] and pr[n, q]["can_use"]
        for z in (q, o, n):
            assert not (it[z]["images"] or it[z]["blocked"] or it[z]["warning"])
        pos = max(ev[i, n]["evidence"], key=lambda e: (e["time"], e["position"]))
        new = hs[pos["position"] - 1]
        nf = fields(new)
        assert (
            nf["qid"] == n
            and nf["date"].isoformat() == pos["time"]
            and nf["date"] < cf["date"]
            and nf["result"] == "正确"
        )
        assert all(x["correct"] for x in ev[i, n]["evidence"])
        assert (new != prev) == bool(changed)

        def one(t):
            card = json.dumps(dict(d, 可引用历史=[t]), ensure_ascii=False)
            msg = left + "\n学情记录\n" + card + "\n预测诊断：" + tail
            target = fields(t)["qid"]
            # The original view gates the history instruction on a reviewed link.
            # The same general instruction applies to all arms. Only M/P/X get a specific link.
            neutral = "根据题面比较新旧题，不能确定的关系不要猜。"
            chat, chosen = ns["view"](
                dict(r, public=[r["public"][0], dict(role="user", content=msg)]),
                reviewed=dict(past=target, qid=q, bridge=neutral),
            )
            assert (
                chosen == target
                and "[" + target + "]题过渡" in chat[1]["content"]
                and "绝不提过去" not in chat[1]["content"]
            )
            chat[1]["content"] = chat[1]["content"].replace(
                "数学联系：" + neutral, "比较要求：" + neutral
            )
            return chat

        a, b = one(prev), one(new)
        assert a[1]["content"].replace(
            json.dumps(prev, ensure_ascii=False), "@"
        ).replace("[" + o + "]题过渡", "@题过渡") == b[1]["content"].replace(
            json.dumps(new, ensure_ascii=False), "@"
        ).replace("[" + n + "]题过渡", "@题过渡")

        def extra(msg, info):
            return [msg[0], dict(msg[1], content=msg[1]["content"] + "\n" + info)]

        pair = pr[n, q]
        m = extra(b, "数学联系：" + pair["shared"] + "。" + pair["delta"])
        views = dict(
            A=a,
            B=b,
            M=m,
            P=extra(m, "追问重点：" + focus[i]),
            X=extra(m, "追问重点：" + focus[S[k ^ 1]]),
        )
        info = dict(
            row=i,
            sample_id=s["sample_id"],
            qid=q,
            peer=S[k ^ 1],
            old=o,
            new=n,
            old_event=hs.index(prev) + 1,
            new_event=pos["position"],
            prediction=r["prediction"],
            strategy=tail.split("教学策略：")[1].splitlines()[0],
            mode=pair["mode"],
            focus=focus[i],
            shared=pair["shared"],
            delta=pair["delta"],
            changed=bool(changed),
        )
        line(out / "cases.jsonl", info)
        stats[q] += 1
        for arm, chat in views.items():
            if arm == "A" and not changed:
                continue
            tokens = prompt(chat)
            assert len(tokens) + 192 <= 32768
            tasks.append(dict(i=i, arm=arm, chat=chat, prompt=tokens))
    assert len(stats) == 16 and set(stats.values()) == {2}
    assert len(tasks) == len({tuple(t["prompt"]) for t in tasks}) == 154
    random.Random(42).shuffle(tasks)
    for x in tasks:
        line(out / "tasks.jsonl", x)
    files = [
        pack,
        src,
        pin,
        oldsrc,
        *sorted(p.glob("*.jsonl")),
        here / "focus.psv",
        Path(__file__),
        here / "forward.py",
    ]
    for f in files[-3:]:
        shutil.copy2(f, out / f.name)
    dump(
        out / "plan.json",
        dict(
            files={str(f): sha(f) for f in files},
            tasks=sha(out / "tasks.jsonl"),
            cases=sha(out / "cases.jsonl"),
            rows=S,
            clusters=stats,
            seed=42,
            cap=154,
            updates=0,
            arms=["A", "B", "M", "P", "X"],
            comparisons=["B-A", "M-B", "P-M", "P-X"],
            primary="paired mean of four Content scores; require both P comparisons; cluster bootstrap by current qid; keep failures",
            smoke=[45, 154],
            max_prompt=max(len(x["prompt"]) for x in tasks),
        ),
    )
    print(len(tasks), stats)


def diagnosis(plan, scope):
    from sklearn.metrics import confusion_matrix, classification_report

    labels = [
        "Recall Failure",
        "Conceptual Gap",
        "Procedural Error",
        "Transfer Deficit",
    ]
    got = []
    truth = []
    for r in read(plan / "cases.jsonl"):
        if r["row"] not in scope:
            continue
        x = raw[r["row"] - 1]
        assert x["sample_id"] == r["sample_id"]
        got.append(r["prediction"])
        truth.append(json.loads(x["messages"][-1]["content"])["diagnosis"])
    assert set(got + truth) <= set(labels) and len(got) == len(scope)
    return dict(
        n=len(scope),
        labels=labels,
        confusion=confusion_matrix(truth, got, labels=labels).tolist(),
        report=classification_report(
            truth, got, labels=labels, output_dict=True, zero_division=0
        ),
        empty=0,
        api=0,
    )


def package(plan, out):
    a = obj(plan / "plan.json")
    assert all(sha(Path(f)) == v for f, v in a["files"].items())
    assert (
        sha(plan / "tasks.jsonl") == a["tasks"]
        and sha(plan / "cases.jsonl") == a["cases"]
    )
    payload = out / "payload"
    payload.mkdir()
    for f in (plan / "tasks.jsonl", here / "forward.py", pin):
        shutil.copy2(f, payload / f.name)
    sources = [
        (
            here.parents[1] / "action_distillation/provenance.py",
            ["digest", "verified_base"],
        ),
        (here.parent / "content_compare.py", ["generate"]),
        (here.parent / "content_opsd.py", ["ids"]),
        (here.parents[1] / "diagnosis_probe/train_official_labels.py", ["new_student"]),
    ]
    py = 'import json,hashlib,torch\nSEED=42\nTARGETS=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")\n'
    for f, n in sources:
        py += snip(f, n)
    compile(py, "original.py", "exec")
    (payload / "original.py").write_text(py, encoding="utf8")
    dump(
        payload / "bind.json",
        dict(
            plan=sha(plan / "plan.json"),
            files={f.name: sha(f) for f in payload.iterdir()},
            sources={f.name: sha(f) for f, _ in sources},
            smoke=a["smoke"],
        ),
    )
    return payload


def verify(plan, out):
    a = obj(plan / "plan.json")
    proof = obj(out / "payload/bind.json")
    assert proof["plan"] == sha(plan / "plan.json") and all(
        sha(out / "payload" / k) == h for k, h in proof["files"].items()
    )
    assert sha(plan / "tasks.jsonl") == proof["files"]["tasks.jsonl"] == a["tasks"]
    result = out / "result"
    cfg = obj(result / "config.json")
    done = obj(result / "done.json")
    assert (
        cfg["bind"] == sha(out / "payload/bind.json")
        and cfg["trainable"] == done["updates"] == 0
        and cfg["pin"] == obj(pin)
    )
    tok = tokenizer()
    srcs = {(t["i"], t["arm"]): t for t in read(plan / "tasks.jsonl")}
    data = read(result / "responses.jsonl")
    assert len(data) == len(srcs) == len(
        {(x["i"], x["arm"]) for x in data}
    ) == 154 and done["sha"] == sha(result / "responses.jsonl")
    for x in data:
        t = srcs[x["i"], x["arm"]]
        assert (
            t["prompt"] == x["prompt"] == prompt(t["chat"]) and len(x["tokens"]) <= 192
        )
        assert tok.decode(x["tokens"], skip_special_tokens=True) == x["content"]
    assert {x["i"] for x in data[:9]} == set(a["smoke"])
    dump(out / "diagnosis_smoke.json", diagnosis(plan, a["smoke"]))
    dump(out / "diagnosis.json", diagnosis(plan, a["rows"]))
    summary = dict(
        n=len(data),
        empty=sum(not x["content"].strip() for x in data),
        cap=sum(len(x["tokens"]) == 192 for x in data),
        sha=done["sha"],
        updates=0,
        api=0,
        plan=proof["plan"],
    )
    dump(out / "verified.json", summary)
    print(summary)


if __name__ == "__main__":
    d = root / sys.argv[1]
    d.mkdir()
    build(d)
    dump(d / "diagnosis.json", diagnosis(d, obj(d / "plan.json")["rows"]))
    package(d, d)
