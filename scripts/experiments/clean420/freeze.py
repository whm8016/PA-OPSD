"""Read-only verification of source and semantic receipts, exclusive publication."""

from .verify import inspect, payload, TOK, DOC, PAN
from . import R, AUD, PANEL, PIN, edits, read, source, rows, textsha, sha, dump, lines
from pathlib import Path
from collections import Counter, defaultdict
import re
from .blind import job, parse, key, path, URL, MODEL, CAP
import json, sys, traceback


def versions():
    changes = defaultdict(list)
    for p in sorted(R.glob("edit_?.txt")) + sorted(R.glob("patch_??.txt")):
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            i, rs, note, s = map(str.strip, line.split("|"))
            changes[int(i)].append(
                dict(
                    file=p.name,
                    refs=[] if rs == "-" else re.split("[,，]", rs),
                    why=note,
                    content=s,
                    hash=textsha(s),
                )
            )
    return changes


def account():
    counts = Counter()
    usage = Counter()
    attempts = []
    for p in sorted(R.glob("runs/*/call*/claim.json")):
        h = read(p)
        v = p.parent
        code = "incomplete"
        response = v / "response.json"
        if response.exists():
            resp = read(response)
            code = resp["choices"][0]["finish_reason"]
            if code == "stop":
                try:
                    parse(resp)
                except (AssertionError, ValueError, KeyError, TypeError):
                    code = "format"
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage[k] += resp["usage"].get(k, 0) or 0
        elif (v / "error.json").exists():
            code = read(v / "error.json")["kind"]
        counts[code] += 1
        attempts.append(dict(i=h["i"], hash=h["hash"], where=v.as_posix(), status=code))
    assert len(attempts) <= CAP and len({r["where"] for r in attempts}) == len(attempts)
    return dict(
        attempts=attempts,
        calls=len(attempts),
        status=counts,
        usage=usage,
        endpoint=URL,
        model=MODEL,
        cap=CAP,
        stages={
            p.name: dict(
                launch=read(p / "launch.json"),
                exit=read(p / "exit.json") if (p / "exit.json").exists() else None,
            )
            for p in (R / "runs").iterdir()
            if p.is_dir()
        },
    )


def findblind(i, r, c):
    h = key(r, c)
    p = path(i, h)
    if not p.exists():
        return None
    z = read(p)
    t = Path(z["attempt"])
    y = read(t / "claim.json")
    resp = read(t / "response.json")
    assert (
        z["hash"] == y["hash"] == h
        and z["i"] == y["i"] == i
        and z["result"] == parse(resp)
    )
    assert y["params"]["messages"] == job(r, c)
    assert (
        read(t.parent / "config.json")["endpoint"] == URL
        and y["params"]["model"] == MODEL
    )
    return z


def crossrecords():
    records = {}
    for letter in "abcd":
        vs = list(rows(R / ("cross_" + letter + ".jsonl")))
        expected = {
            int(l.split("|")[0])
            for l in (R / ("edit_" + letter + ".txt"))
            .read_text(encoding="utf-8-sig")
            .splitlines()
            if l.strip()
        }
        assert len(vs) == len(expected) and {v["i"] for v in vs} == expected, letter
        for v in vs:
            assert (
                v["i"] not in records
                and v["verdict"] in ("PASS", "FIX")
                and v["reason"]
            )
            records[v["i"]] = v
    return records


def read_decisions():
    decisions = {}
    for f in sorted(R.glob("decision_??.jsonl")):
        for x in rows(f):
            decisions[x["i"], x["hash"]] = x["why"]
    return decisions


def independent():
    """Include separate readers on the exact text. Never ignore a dissent."""
    out = defaultdict(list)
    for p in sorted(R.glob("extra_review??.jsonl")):
        ids = set()
        group = list(rows(p.with_name(p.name.replace("review", "blind"))))
        original = source()
        index = {t["i"]: t for t in group}
        assert len(index) == len(group)
        for r in rows(p):
            i = r["i"]
            assert i not in ids
            ids.add(i)
            a = index[i]
            assert (
                a["public"] == original[i - 1]["public"]
                and textsha(a["content"]) == r["hash"]
            )
            assert all(
                isinstance(r[k], str) and r[k].strip()
                for k in ("slots", "history", "math", "next")
            )
            assert isinstance(r["issues"], list) and all(
                isinstance(t, str) and t.strip() for t in r["issues"]
            )
            out[(i, r["hash"])].append(dict(reader=p.name, **r))
        assert ids == set(index)
    return out


def trace(e, change, review):
    """Index the whole-response verdict and its evidence, not new model votes."""
    assert review["status"] == "pass" and not review["unresolved"]
    t = change["final"]
    assessment = (
        review["blind"]["result"] if review["blind"] else review["second_read"][0]
    )
    refs = [x["index"] for x in e["chosen"]]
    spans = [
        [p.start(), p.end(), p.group()]
        for p in re.finditer(r"[^。！？；]*[。！？；]|[^。！？；]+$", t)
    ]
    assert "".join(r[2] for r in spans) == t
    return dict(
        i=e["i"],
        qid=e["qid"],
        hash=review["hash"],
        spans=spans,
        event_indices=refs,
        decision=review["adjudication"],
        rules={
            "R1": "可见且严格更早" if refs else "无具体旧题引用",
            "R2": assessment["history"],
            "R3": "未留有未决的经历断言，见同号 review 的 history、issues 与裁决",
            "R4": "见同题 questions 的 proof 和同号 review 的 math 与裁决",
            "R5": assessment["slots"],
            "R6": assessment["next"],
            "R7": [e["opportunity"]["relation"], change["why"]],
            "R8": dict(target_tokens=e["token_lengths"][-1], roundtrip=True),
        },
        scope="整条综合通过。各句及各项为复核证据索引，歧义按裁决和题解处理。",
    )


def baseline(ev):
    labels = {}
    for j, letter in enumerate("abc"):
        b = read(R / f"baseline_{letter}.json")
        assert b["seen"] == list(range(140 * j + 1, 140 * (j + 1) + 1))
        for field in ("no_step", "no_history", "useful"):
            assert sorted(set(b[field])) == b[field] and set(b[field]) <= set(b["seen"])
        assert not set(b["no_history"]) & set(b["useful"])
        for i in b["seen"]:
            labels[i] = dict(
                step=i not in b["no_step"],
                history=i not in b["no_history"],
                useful=i in b["useful"],
            )
    c = Counter()
    for e in ev:
        v = labels[e["i"]]
        e["baseline"] = v
        c.update(v)
        c["useful_both"] += v["useful"] and bool(e["chosen"])
        c["useful_new"] += not v["useful"] and bool(e["chosen"])
        c["useful_lost"] += v["useful"] and not e["chosen"]
    return c


def prepare(dest):
    seq, ev, ch, qs, stats = inspect()
    assert not stats["warnings"], stats["warnings"]
    assert not stats["after"]["over192"]
    d = edits()
    v = versions()
    cross = crossrecords()
    ac = account()
    dump(dest / "account.json", ac)
    links = {r["i"]: r for r in rows(R / "links.jsonl")}
    assert set(links) == set(d) and len(list(rows(R / "links.jsonl"))) == 420
    decisions = read_decisions()
    ind = independent()
    totals = Counter()
    review = []
    pending = []
    original = source()
    for e, a, b, r in zip(ev, original, seq, ch, strict=True):
        i = e["i"]
        t = b["content"]
        xh = textsha(t)
        ed = d[i]
        cr = cross[i]
        c0 = v[i]
        assert cr["hash"] in [c["hash"] for c in c0], (i, cr)
        assert c0[-1]["hash"] == xh and len(c0) == len(set(c["hash"] for c in c0))
        lk = links[i]
        use = lk["usable"]
        has = bool(ed["refs"])
        best = str(lk["best"])
        assert isinstance(use, bool) and lk["relation"]
        if use:
            assert best in [y["id"] for y in e["events"]], (i, lk)
        totals["usable"] += use
        totals["used_when_usable"] += use and has
        totals["old_visible_when_usable"] += use and bool(e["visible_refs"])
        totals["old_best"] += use and best in e["visible_refs"]
        totals["new_best"] += use and best in ed["refs"]
        totals["cross_fix"] += cr["verdict"] == "FIX"
        totals["cross_changed"] += cr["hash"] != xh
        totals["different_old"] += bool(
            e["visible_refs"] and not set(e["visible_refs"]) & set(ed["refs"])
        )
        totals["dropped"] += bool(e["visible_refs"] and not has)
        e["opportunity"] = lk
        r["versions"] = c0
        r["source_flags"] = e["source_notes"]
        reason = decisions.get((i, xh), "")
        flag = []
        if cr["verdict"] == "FIX" and cr["hash"] == xh:
            flag.append("unchanged disputed text")
        if use != has:
            flag.append("link decision")
        z = findblind(i, a, t)
        others = ind.get((i, xh), [])
        for extra in others:
            flag.extend(extra["issues"])
        totals["fresh_context"] += bool(others)
        totals["both"] += bool(others and z)
        totals["independent_final"] += bool(z or others)
        if z:
            totals["blind"] += 1
            if z["result"]["issues"]:
                flag.extend(z["result"]["issues"])
        if reason:
            totals["adjudicated"] += 1
        if not (z or others) or (flag and not reason):
            pending.append(dict(i=i, why=flag, missing=not (z or others)))
        review.append(
            dict(
                i=i,
                id=a["id"],
                hash=xh,
                independent_cross=cr,
                blind=z,
                second_read=others,
                adjudication=reason,
                unresolved=flag if not reason else [],
                status="pending"
                if not (z or others) or (flag and not reason)
                else "pass",
            )
        )
    stats["totals"] = totals
    stats["baseline"] = baseline(ev)
    stats["pending"] = pending
    fit = read(PAN)["fit"]
    assert len(set(fit)) == len(fit) == 128 and set(fit) < set(x["id"] for x in ev)
    stats["fit_in_train"] = len(fit)
    lines(dest / "candidate.jsonl", seq)
    lines(dest / "evidence.jsonl", ev)
    lines(dest / "changes.jsonl", ch)
    lines(dest / "questions.jsonl", qs.values())
    lines(dest / "review.jsonl", review)
    dump(dest / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False))
    assert not pending and len(review) == 420
    lines(dest / "trace.jsonl", [trace(*z) for z in zip(ev, ch, review, strict=True)])
    assert (
        list(rows(dest / "candidate.jsonl")) == seq
        and list(rows(dest / "review.jsonl")) == review
    )
    from .view import render

    render(dest)
    audit_pins = {p.name: sha(p) for p in dest.iterdir() if p.is_file()}
    out = dest / "sft420_clean_v1.jsonl"
    package = dict(
        version="SFT420-Clean-v1",
        protocol=sha(DOC),
        artifacts=audit_pins,
        original=PIN,
        sha256=sha(dest / "candidate.jsonl"),
        ordered_ids=[x["id"] for x in seq],
        individual_sha256=[e["content_sha"] for e in ev],
        model="Qwen2.5-7B-Instruct",
        fields=["content"],
        tokenizer={f.name: sha(f) for f in TOK.glob("*.json")},
        input="Original Harness, unchanged. Router not certified strict time.",
        validation="Codex cross-check plus independent blind reads (BUPT DeepSeek and/or separate Codex context). No human adjudicator. No model training or evaluation.",
        source_code={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
    )
    lines(out, seq)
    assert list(rows(out)) == seq and sha(out) == package["sha256"]
    dump(dest / "release.json", package)


def load_clean(folder, expected):
    if not __debug__:
        raise RuntimeError("assertions required")
    folder = Path(folder)
    m = read(folder / "release.json")
    p = folder / "sft420_clean_v1.jsonl"
    assert sha(p) == m["sha256"] == expected and m["original"] == PIN
    for f, h in m["artifacts"].items():
        assert sha(folder / f) == h
    data = list(rows(p))
    assert len(data) == 420 and [r["id"] for r in data] == m["ordered_ids"]
    for a, b, h in zip(source(), data, m["individual_sha256"], strict=True):
        payload(a, b)
        assert textsha(b["content"]) == h
    return data


if __name__ == "__main__":
    dest = R / sys.argv[1]
    dest.mkdir()
    pins = [
        p
        for p in R.iterdir()
        if p.is_file() and p.suffix in {".txt", ".jsonl", ".json"}
    ]
    dump(
        dest / "source.json",
        dict(
            original=PIN,
            keys=[x["id"] for x in source()],
            files={p.name: sha(p) for p in pins},
            raw=read(AUD / "config.json")["source_sha256"],
            fit=sha(PAN),
            dev=sha(PANEL / "inputs/dev.jsonl"),
        ),
    )
    try:
        prepare(dest)
    except BaseException:
        (dest / "failure.log").write_text(traceback.format_exc(), encoding="utf8")
        raise
