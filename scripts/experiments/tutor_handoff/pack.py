"""Segment original replies without changing the student-facing text."""

from pathlib import Path
from hashlib import sha256
import json, sys, re
from collections import defaultdict

ROOT = Path("outputs/pa_opsd")
PACK = ROOT / "lesson_rank_20261216_r1/pack01"
G = ROOT / "grounded_opd_bupt_20261215_r1/uniform"
S = ROOT / "grounded_replication_20261216_r1/joint314"
LAB = Path("data/pa_opsd/tutor_handoff_20261216")


def load(f):
    return json.loads(f.read_text("utf8"))


def rows(f):
    return list(map(json.loads, f.read_text("utf8").splitlines()))


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def write(f, a):
    with f.open("x", encoding="utf8") as w:
        for r in a:
            print(json.dumps(r, ensure_ascii=False), file=w)


def dump(f, a):
    with f.open("x", encoding="utf8") as w:
        json.dump(a, w, ensure_ascii=False, indent=1)


def salt(*args):
    return sha256(str(args).encode()).hexdigest()


def ends(t):
    out = []
    for m in re.finditer(r"[。？?！!；;]+[”’）】」』]*|\n+", t):
        i = len(t[: m.end()].rstrip())
        last = out[-1] if out else 0
        if i <= last or not t[last:i].strip():
            continue
        if (
            t[i - 1] in "：:，、（(+-÷×=—"
            or t[:i].count("（") != t[:i].count("）")
            or t[:i].count("“") != t[:i].count("”")
        ):
            continue
        if len(t[last:i].strip()) < 3 and t[i - 1] not in "。？?！!":
            continue
        out.append(i)
    if out and not t[out[-1] :].strip():
        out.pop()
    return out + [len(t)]


def question(v):
    h = v["public"][1]["content"].split("知识点:")[0].splitlines()
    return h[1][1:-1], "\n".join(h[2:]).strip().replace("$", "")


def record(t, v, i):
    q, stem = question(v)
    return dict(q=q, stem=stem, i=i, t=t, ends=ends(t), image="image_" in stem)


def run(out):
    from tokenizers import Tokenizer

    out.mkdir()
    tokenizer = Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )
    a = load(PACK / "manifest.json")
    paths = [
        PACK / "manifest.json",
        PACK / "train.jsonl",
        PACK / "public.jsonl",
        G / "rollouts.jsonl",
    ]
    for k, f in zip(["train", "dev"], paths[1:3], strict=True):
        assert a[k] == digest(f)
    tr = rows(paths[1])
    dev = rows(paths[2])
    assert (
        len(tr) == 420
        and len(dev) == 140
        and len({r["id"].split("||")[0] for r in tr + dev}) == 560
    )
    assert {question(r)[0] for r in tr}.isdisjoint(question(r)[0] for r in dev)
    logs = {r["id"]: r for r in rows(paths[3])}
    assert len(logs) == 420 and digest(paths[3]) == a["sources"]["uniform"]["rollouts"]
    byq = defaultdict(list)
    for i, v in enumerate(tr, 1):
        raw = logs[v["id"]]
        assert tokenizer.decode(raw["tokens"], skip_special_tokens=False) == raw["response"]
        t = tokenizer.decode(raw["tokens"], skip_special_tokens=True)
        assert t in v["texts"]
        r = record(t, v, i)
        if not r["image"]:
            byq[r["q"]].append(r)
    train = [min(g, key=lambda v: salt(1216, v["i"])) for g in byq.values()]
    write(out / "train.jsonl", train)
    prior = None
    full = []
    mapping = []
    for arm, d in [("joint42", G), ("joint314", S)]:
        f = d / "generate/responses.jsonl"
        cfg = load(d / "generate/config.json")
        assert cfg["greedy"] and cfg["max_new_tokens"] == 192 and cfg["batch_size"] == 4
        assert cfg["base_revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
        assert digest(f) == a["sources"][d.name]["dev"]
        paths.extend([f, d / "generate/config.json"])
        prompts = []
        for i, (v, w) in enumerate(zip(dev, rows(f), strict=True), 1):
            assert v["id"] == w["id"] and len(w["tokens"]) <= 192
            assert v["texts"][a["names"].index(d.name)] == w["content"]
            assert (
                tokenizer.decode(w["tokens"], skip_special_tokens=True) == w["content"]
            )
            prompts.append(w["prompt"])
            r = record(w["content"], v, i)
            full.append(dict(r, arm=arm))
            if not r["image"]:
                mapping.append(dict(r, arm=arm))
        if prior is not None:
            assert prompts == prior
        prior = prompts
    assert len(mapping) == 172
    mapping = sorted(mapping, key=lambda r: salt(1216, r["i"], r["arm"]))
    write(out / "all.jsonl", full)
    write(out / "key.jsonl", [[r["arm"], r["i"]] for r in mapping])
    write(
        out / "blind.jsonl",
        [{k: v for k, v in r.items() if k not in ["i", "arm"]} for r in mapping],
    )
    dump(
        out / "lock.json",
        {
            str(f): digest(f)
            for f in [
                *paths,
                *out.glob("*.jsonl"),
                Path(__file__),
                out.parent / "实验约定.md",
            ]
        },
    )
    print(len(train), len(mapping), len(full))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
