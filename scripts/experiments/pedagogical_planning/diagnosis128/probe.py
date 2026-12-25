"""Same-prompt interventions at the first Diagnosis token. Never used as official predictions."""

import sys, os, json, hashlib, re, shutil, traceback
from collections import defaultdict
from .run import b, remote, D, ROOT, HERE
from .state import visible, data, dt, TABLE
from .control import checked
from ..structure128.score import unique


def compact(memory):
    answers = [
        dict(id="Q" + str(j + 1), answer=v["answer"]) for j, v in enumerate(memory)
    ]
    assert len(answers) == 3
    return (
        json.dumps(dict(memory=answers), ensure_ascii=False)[:-1] + ', "diagnosis": "'
    )


def number(h):
    a = visible(h)["any_tag"]
    v = "没有更早成功" if not a["correct"] else str(a["days"]) + "个完整日"
    return f"严格早于本题、至少共用一个知识标签的记录中，答对{a['correct']}/{a['n']}次，距上次答对的时间为{v}。共用标签不能证明解法相同。"


def evidence(h):
    past = [
        e
        for e in h[:-1]
        if dt(e) < dt(h[-1])
        and e["ok"]
        and e["q"] != h[-1]["q"]
        and set(e["tags"]) & set(h[-1]["tags"])
    ]

    def key(e):
        tags = set(e["tags"])
        return (
            int(h[-1]["tags"][-1] in tags),
            len(tags & set(h[-1]["tags"])),
            dt(e),
            e["q"],
        )

    def brief(e):
        return f"[{e['q']}] " + e["body"][:280]

    picks = []
    seen = set()
    for e in sorted(past, key=key, reverse=True):
        if e["q"] not in seen:
            picks.append(brief(e))
            seen.add(e["q"])
        if len(picks) == 2:
            break
    return (
        "曾答对的候选题（仅按知识标签和时间选取）"
        + ("；".join(picks) or "无")
        + "。对照本题的已知、所求和必要操作。想一想，旧题方法能否直接沿用，还是必须先识别新的数学关系？图片未给出时不推断图中内容。"
    )


def teacher(h, k, select, pairs):
    r = select[k]
    assert r["current"] == h[-1]["q"]
    facts = []
    for q in sorted(set(r["eligible"] + r["steps"])):
        old = [e for e in h[:-1] if e["q"] == q and dt(e) < dt(h[-1]) and e["ok"]]
        if not old or q == r["current"]:
            continue
        rel = pairs[r["current"], q]
        if rel["kind"] not in ("同构", "变式", "步骤") or not rel["shared"]:
            continue
        facts.append(
            f"先前答对[{q}]，共用推理为{rel['shared']}。适用范围或变化为{rel['delta']}。"
        )
    return "".join(facts[:2])


def measured(h):
    a = visible(h)["any_tag"]
    gap = "同标签题暂无成功记录" if a["days"] is None else f"距上次答对{a['days']}天"
    return f"此前至少一个知识标签相同的题答对{a['correct']}/{a['n']}，{gap}。"


def with_reason(own, reason):
    closing = ', "diagnosis": "'
    assert own.endswith(closing)
    return (
        own[: -len(closing)]
        + ', "reason": '
        + json.dumps(reason, ensure_ascii=False)
        + closing
    )


def cases(arm, split):
    assert os.environ["PYTHONHASHSEED"] == "0"
    e = b.official()
    ids, meta, hist = data()
    tok = b.Tokenizer.from_file(str(b.TOK))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    starts = {l: enc(l)[0] for l in b.LABELS}
    assert len(set(starts.values())) == 4
    assert split in ("fit", "dev")
    assert arm in ("joint", "plain", "base") or (arm == "prior" and split == "dev")
    raw = {}
    if split == "dev":
        g = unique(b.ARCH / "gold.jsonl")
        inp = unique(b.ARCH / "inputs.jsonl")
        hashes = b.load(b.ARCH / "manifest.json")["prompt_sha256"]
        if arm == "base":
            pred = unique(b.ARCH / "base.jsonl")
        else:
            src = b.ROOT / "official01" if arm == "joint" else ROOT / "generate02"
            if arm == "prior":
                src = ROOT / "prior_dev02"
            checked(src)
            pred = unique(src / "result/pred.jsonl")
            for r in b.rows(src / "result/raw.jsonl"):
                raw[r["key"]] = r["text"]
    else:
        train = b.load(D / "train.json")
        select = {r["sample_id"]: r for r in b.rows(TABLE / "train420.jsonl")}
        pairs = {(r["current"], r["old"]): r for r in b.rows(TABLE / "pairs.jsonl")}
    group = defaultdict(list)
    for k in ids[split]:
        group[hist[k][-1]["q"]].append(k)
    rows = []
    checks = []
    for j, k in enumerate(ids[split]):
        h = hist[k]
        x = meta[k]
        if split == "dev":
            q = dict(_key=k, memory=[dict(query=a["query"]) for a in g[k]["memory"]])
            msg = e._build_prompts(inp[k], q)
            assert (
                hashlib.sha256(json.dumps(msg, ensure_ascii=False).encode()).hexdigest()
                == hashes[k]
            )
            prompt = b.encoded(tok, *msg)
            gold = compact(g[k]["memory"])
        else:
            r = train[j]
            assert r["i"] == x["i"]
            prompt = r["prompt"]
            t = r["tokens"][: r["mask"].index(r["fields"].index("diagnosis"))]
            gold = tok.decode(t)
            assert enc(gold) == t and gold.endswith('"diagnosis": "')
        # Share only the official message up to the end of user content.
        end = enc("<|im_end|>\n<|im_start|>assistant\n")
        assert prompt[-len(end) :] == end
        suffix = {"gold": end + enc(gold)}
        own = gold
        valid = False
        if split == "dev":
            valid = bool(pred[k]["diagnosis"])
            if valid:
                own = compact(pred[k]["memory"])
                if k in raw:
                    matches = list(re.finditer(r'"diagnosis"\s*:\s*"', raw[k]))
                    assert len(matches) == 1
                    prefix = raw[k][: matches[0].end()]
                    label = pred[k]["diagnosis"]
                    assert raw[k][len(prefix) :].startswith(label)
                    assert enc(raw[k])[: len(enc(prefix)) + 1] == enc(prefix) + [
                        starts[label]
                    ]
                    suffix["replay"] = end + enc(prefix)
            else:
                own = compact([dict(answer="")] * 3)
        suffix["own"] = end + enc(own)
        suffix["empty"] = end + enc(compact([dict(answer="")] * 3))
        suffix["first"] = end + enc('{"diagnosis": "')
        stat = number(h)
        peers = group[h[-1]["q"]]
        peer = peers[(peers.index(k) + 1) % len(peers)]

        def add(name, msg):
            suffix[name] = enc("\n\n" + msg) + end + enc(own)

        add("state", stat)
        add("swapped", number(hist[peer]))
        ev = evidence(h)
        add("math", ev)
        add("both", stat + ev)
        facts = ""
        if arm == "prior":
            # Only a reason emitted before the diagnosis can be a causal prefix.
            body = ""
            if valid and re.search(r'"reason"\s*:', prefix):
                body = pred[k]["reason"]
            s1, s2 = measured(h), measured(hist[peer])
            pat = r"^此前至少一个知识标签相同的题答对\d+/\d+，(?:距上次答对\d+天|同标签题暂无成功记录)。"
            suffix["generated_reason"] = end + enc(with_reason(own, body))
            suffix["facts_only"] = end + enc(with_reason(own, s1))
            suffix["wrong_facts"] = end + enc(with_reason(own, s2))
            suffix["corrected"] = end + enc(with_reason(own, re.sub(pat, s1, body)))
            suffix["counterfactual"] = end + enc(
                with_reason(own, re.sub(pat, s2, body))
            )
            facts = "matched" if re.match(pat, body) else ""
        if split == "fit":
            facts = teacher(h, k, select, pairs)
            add("verified", stat + ev + facts)
        assert all(
            len(prompt) - len(end) + len(seq) <= 32768 for seq in suffix.values()
        )
        rows.append(dict(i=x["i"], context=prompt[: -len(end)], suffix=suffix))
        checks.append(
            dict(
                i=x["i"],
                key=k,
                q=x["q"],
                peer=meta[peer]["i"],
                valid=valid,
                swap_changed=number(hist[peer]) != stat,
                stat=stat,
                ev=ev,
                verified=facts,
                length=len(prompt),
            )
        )
    return rows, checks, starts


def pack(out, arm, split, mode):
    rows, checks, starts = cases(arm, split)
    assert mode in ("short", "full", "local")
    if mode == "short":
        idx = sorted(range(len(rows)), key=lambda j: checks[j]["length"], reverse=True)[
            :2
        ]
        rows, checks = [rows[j] for j in idx], [checks[j] for j in idx]
    if mode == "full":
        assert b.load(ROOT / "probe_accept01/verified.json")["cache_ok"]
    p = out / "payload"
    p.mkdir()
    b.save(out / "samples.json", checks)
    b.save(p / "cases.json", rows)
    shutil.copy(b.PIN, p / "pin.json")
    worker = HERE / "probe_worker.py"
    if mode == "full":
        import ast

        tested = ROOT / "cache02/payload/worker.py"
        assert (
            b.sha(tested)
            == b.load(ROOT / "cache02/payload/config.json")["files"]["worker.py"]
        )
        assert ast.dump(ast.parse(worker.read_text("utf8"))) == ast.dump(
            ast.parse(tested.read_text("utf8"))
        )
        worker = tested
    shutil.copy(worker, p / "worker.py")
    compile((p / "worker.py").read_text("utf8"), "worker.py", "exec")
    if arm != "base":
        src = b.ROOT / "learn01" if arm == "joint" else ROOT / "plain02"
        if arm == "prior":
            src = ROOT / "prior02"
        checked(src)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(src / "result/adapter" / name, p)
    b.save(
        p / "config.json",
        dict(
            files={f.name: b.sha(f) for f in p.iterdir()},
            starts=starts,
            adapter=arm != "base",
            arm=arm,
            split=split,
            short=mode == "short",
        ),
    )
    return p


if __name__ == "__main__":
    tag, arm, split, mode = sys.argv[1:]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        p = pack(out, arm, split, mode)
        if mode != "local":
            remote(out, p, "short" if mode == "short" else "full")
        (out / "status").write_text("prepared" if mode == "local" else "complete")
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        (out / "status").write_text("failed")
        raise
