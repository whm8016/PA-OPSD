"""Offline SFT420 source and candidate validation. No network access or weight loading."""

from . import (
    R,
    AUD,
    BASE,
    PANEL,
    PIN,
    edits,
    source,
    rows,
    dump,
    read,
    lines,
    textsha,
    sha,
    Path,
    re,
    json,
)
from datetime import datetime
from collections import Counter
from statistics import median, quantiles
from ..factedu.guard import flags

TOK = Path(".codex_tmp/directed_evidence_tokenizer_20261211")
DATA = Path("data/longtutor/repo/data/XES3G5M")
IMG = Path("data/xes3g5m/official/XES3G5M/metadata/images")
DOC = Path("docs/LongTutor_SFT420_清洗与验收_v1.md")
PAN = BASE / "pedagogical_planning/structure128_20261220_r1/data01/panel.json"
SRC2 = BASE / "gold_evidence_first/inputs_v1"


def q(t):
    return re.match(r"^\[(\d+)\]", t).group(1)


def ts(t):
    return datetime.fromisoformat(t.split("时间: ")[-1].splitlines()[0].strip())


def norm(t):
    return t.strip().replace("\r", "")


def digest(x):
    return textsha(
        json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    )


def payload(a, b):
    assert a.keys() == b.keys() and {k: a[k] for k in a if k != "content"} == {
        k: b[k] for k in b if k != "content"
    }
    s = b["content"]
    assert isinstance(s, str) and s and s == s.strip()
    assert not re.search(
        r"[\[\]【】$\\\x00-\x1f]|<\||\|>|question_|image_|教学策略|预测诊断|学情卡|题号|刚才|刚刚|已经掌握|很快就|第一次接触|正确选项是|[A-Za-z]{6,}",
        s,
    ), s


def questions(ev):
    questions = {}
    for p in sorted(R.glob("math_?.jsonl")):
        for v in rows(p):
            assert v["qid"] not in questions and all(
                v[x] for x in ("proof", "guide", "avoid", "limit", "slots")
            )
            questions[v["qid"]] = v
    assert len(questions) == 112 and set(questions) == {x["qid"] for x in ev}
    for k, v in questions.items():
        group = [e for e in ev if e["qid"] == k]
        stems = set(norm(z["question"].split("时间: ")[0]) for z in group)
        assert len(stems) == 1, k
        t = stems.pop()
        files = set(re.findall(r"question_\d+-image_\d+", t))
        if k == "5812":
            files.update("question_5812-image_" + str(n) for n in range(3))
        assert (v["limit"] == "原图已核") == bool(files), k
        img = {name: sha(IMG / (name + ".png")) for name in sorted(files)}
        if k == "202":
            v["proof"] = v["proof"].replace("能整除8", "能被8整除")
        if k == "1842":
            v["proof"] = v["proof"].replace(
                "原末位9不能整除5", "原末位为9，原数不能被5整除"
            )
            v["guide"] = v["guide"].replace("整除5", "被5整除")
        v.update(
            stem=t,
            image_sha256=img,
            indices=[z["i"] for z in group],
            reference=group[0]["reference"],
        )
    return questions


def units(lens):
    return dict(
        median=median(lens),
        p90=quantiles(lens, n=10, method="inclusive")[8],
        max=max(lens),
        over192=sum(v > 192 for v in lens),
        total=sum(lens),
    )


def inspect():
    if not __debug__:
        raise RuntimeError("assertions required")
    from ..study_cards.plan_a import train
    from transformers import AutoTokenizer

    source_rows = source()
    d = edits()
    cfg = read(AUD / "config.json")
    assert (
        set(d) == set(range(1, 421)) and [r["id"] for r in source_rows] == cfg["keys"]
    )
    assert (
        len(set(cfg["keys"])) == len(set(t.split("||")[0] for t in cfg["keys"])) == 420
    )
    for name, h in list(cfg["source_sha256"].items())[:4]:
        assert sha(Path(name)) == h
    raw = {r["_key"]: r["content"] for r in rows(DATA / "human_an_updated.jsonl")}
    histories = {
        str(r["uid"]) + "||" + textsha(r["question_info"]): r
        for r in rows(DATA / "history_features_lastq.jsonl")
    }
    ev = list(rows(AUD / "逐人证据.jsonl"))
    qs = questions(ev)
    first = list(rows(SRC2 / "sft_memory_first.jsonl"))
    dev = list(rows(SRC2 / train.data.DEV_PROMPTS))
    overlap = train.data.overlaps(first, dev)
    assert (
        not any(overlap.values())
        and len(dev) == 140
        and set(cfg["keys"]) == {x["sample_id"] for x in first}
    )
    assert (
        sha(PANEL / "inputs/dev.jsonl")
        == read(PANEL / "inputs/manifest.json")["hashes"]["dev"]
    )
    assert not set(cfg["keys"]) & {v["id"] for v in rows(PANEL / "inputs/dev.jsonl")}
    tok = AutoTokenizer.from_pretrained(str(TOK), local_files_only=True)
    assert tok.eos_token_id == 151645
    seq = []
    warnings = {}
    lens = []
    old = []
    evid = []
    records = []
    prev = rows(BASE / "plan_a_55053_20261215_r1/epi420/rollouts.jsonl")
    for i, (a, z, f, roll) in enumerate(
        zip(source_rows, ev, rows(PANEL / "audit.jsonl"), prev, strict=True), 1
    ):
        x = d[i]
        b = dict(a, content=x["content"])
        payload(a, b)
        k = a["id"]
        hist = histories[k]
        now = hist["question_info"]
        assert (
            k == z["key"] == f["id"] == roll["id"]
            and i == z["i"]
            and a["content"] == raw[k] == z["content"]
        )
        assert q(now) == z["qid"] == f["qid"] and now == z["question"]
        pub = a["public"][1]["content"]
        assert norm(now) == norm(pub.split("\n学情记录\n")[0].removeprefix("当前题\n"))
        c = json.loads(pub.split("学情记录\n")[1].splitlines()[0])
        assert c == z["card"]
        vis = c["可引用历史"]
        events = []
        for j, v in enumerate(vis):
            places = [
                n for n, t in enumerate(hist["history_info"]) if norm(t) == norm(v)
            ]
            assert places and ts(v) < ts(now), (i, j, places)
            events.append(
                dict(
                    id=q(v),
                    index=j,
                    raw_index=places,
                    correct="结果: 正确" in v,
                    delta_seconds=(ts(now) - ts(v)).total_seconds(),
                    record=v,
                )
            )
        assert len(set(x["refs"])) == len(x["refs"]) and all(
            sum(q(t) == r for t in vis) == 1 for r in x["refs"]
        ), i
        chosen = [t for t in events if t["id"] in x["refs"]]
        assert not ("答对" in b["content"] or "做对" in b["content"]) or any(
            v["correct"] for v in chosen
        ), i
        w = flags({"history": events, "qid": q(now)}, {"demo": b["content"]})["demo"]
        if w:
            warnings[i] = w
        p, y = train.tokens_for(tok, b)
        po, yo = train.tokens_for(tok, a)
        assert (
            p == po == roll["prompt"]
            and len(yo) == f["tokens"]
            and y[-1] == tok.eos_token_id
        )
        assert tok.decode(y[:-1], skip_special_tokens=False) == b["content"]
        assert len(y) <= 192 and not set(tok.all_special_ids) & set(y[:-1]), i
        chat = tok.apply_chat_template(
            b["public"] + [dict(role="assistant", content=b["content"])], tokenize=False
        )
        assert tok.encode(chat.rstrip("\n"), add_special_tokens=False) == p + y, (
            i,
            "boundary",
        )
        lens.append(len(y))
        old.append(len(yo))
        origrefs = set(re.findall(r"\[(\d+)\]", a["content"])) - {q(now)}
        evid.append(
            dict(
                i=i,
                id=k,
                qid=q(now),
                question=now,
                public_sha=digest(a["public"]),
                events=events,
                chosen=chosen,
                original_refs=sorted(origrefs),
                visible_refs=sorted(origrefs & {q(t) for t in vis}),
                outside=f["outside"],
                original_matched=z["matched"],
                source_notes=z["notes"],
                tier=z["tier"],
                diagnosis_conflict=f["conflict"],
                token_lengths=[len(p), len(yo), len(y)],
                prompt_hash=digest(p),
                target_hash=digest(y),
                content_sha=textsha(b["content"]),
            )
        )
        records.append(
            dict(i=i, id=k, raw=a["content"], final=b["content"], why=x["why"])
        )
        seq.append(b)
    assert len(seq) == len({v["content"] for v in seq}) == 420
    stats = dict(
        n=len(seq),
        questions=len(qs),
        image_questions=sum(bool(x["image_sha256"]) for x in qs.values()),
        image_rows=sum(bool(qs[e["qid"]]["image_sha256"]) for e in evid),
        overlap=overlap,
        before=units(old),
        after=units(lens),
        warnings=warnings,
        diagnosis_conflict=sum(e["diagnosis_conflict"] for e in evid),
        original_refs=sum(bool(e["original_refs"]) for e in evid),
        visible_refs=sum(bool(e["visible_refs"]) for e in evid),
        matched=sum(bool(e["chosen"]) for e in evid),
        empty_card=sum(not e["events"] for e in evid),
        preserved=sum(
            bool(set(e["visible_refs"]) & {v["id"] for v in e["chosen"]}) for e in evid
        ),
        introductions=[
            Counter(v["content"][:4] for v in group).most_common(8)
            for group in (source_rows, seq)
        ],
        edited=sum(a != b for a, b in zip(source_rows, seq)),
        tokenizer=type(tok).__name__,
        eos=tok.eos_token_id,
    )
    return seq, evid, records, qs, stats


if __name__ == "__main__":
    import sys, traceback

    dest = R / sys.argv[1]
    dest.mkdir()
    dump(
        dest / "config.json",
        dict(code=sha(Path(__file__)), source=PIN, keys=[r["id"] for r in source()]),
    )
    try:
        seq, ev, ch, qs, stats = inspect()
        lines(dest / "candidate.jsonl", seq)
        lines(dest / "evidence.jsonl", ev)
        lines(dest / "questions.jsonl", qs.values())
        dump(dest / "stats.json", stats)
        print(stats)
    except BaseException:
        (dest / "failure.log").write_text(traceback.format_exc(), encoding="utf8")
        raise
