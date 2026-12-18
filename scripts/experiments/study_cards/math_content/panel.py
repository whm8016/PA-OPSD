"""Bind all candidate texts, pre-existing judgements and the newly masked math audit."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from ..harness.cross_scores import vector
from ..lesson_rank.evaluate import bind
from ..lesson_rank.pack import (
    FOLDERS,
    REP,
    extract,
    fields,
    load,
    read,
    sha,
    write,
)
from .blind import NEW, OLD, OTHER, PACK

LABELS = "fe35d14de183310d6f51421f32c3ff98557c1fc49c34ddd9917d8d24b8b2ad06"


def obtain(root):
    b = root / "blind01"
    info = load(b / "manifest.json")
    assert all(sha(Path(p)) == h for p, h in info["files"].items())
    assert sha(b / "labels.jsonl") == LABELS
    labels = {}
    inputs = {}

    def add(i, a, text, flag, note, code):
        assert (i, a) not in labels
        assert flag in ("error", "no_explicit_error", "unclear")
        labels[i, a] = {"text": text, "flag": flag, "note": note, "code": code}

    for f in [b, REP, OTHER]:
        files = [
            f / (name + ".jsonl")
            for name in (
                ["lookup", "read", "labels"]
                if f == b
                else ["math_key", "math_read", "math_labels"]
            )
        ]
        inputs.update({str(p): sha(p) for p in files})
        for k, t, l in zip(*(read(p) for p in files), strict=True):
            assert k["code"] == t["code"] == l["code"]
            if f != b:
                assert t["qid"] == l["qid"]
            arm = ("shuffled_" if f == OTHER else "") + k["arm"]
            add(k["idx"], arm, t["text"], l["flag"], l["note"], k["code"])
    for z in read(OLD):
        add(
            z["i"] - 1,
            "uniform",
            z["original"],
            "no_explicit_error" if z["old"] == "not_identified" else z["old"],
            z["note"],
            z["i"],
        )
    assert len(labels) == 288
    return labels, info, inputs


def run(root, out):
    assert __debug__
    out.mkdir()
    labels, info, inputs = obtain(root)
    pub = read(PACK / "public.jsonl")
    cache, archive = bind(pub, load(PACK / "manifest.json"))
    protocol = archive["protocol"]
    gen = {d.name: d for d in FOLDERS}
    for k in ("sft314", "consistent314"):
        path = OTHER / k
        folder = path / "evaluation"
        cfg = load(folder / "config.json")
        assert all(cfg[a] == b for a, b in protocol.items())
        assert cfg["sha256"][k] == sha(path / "generate/responses.jsonl")
        name = "shuffled_" + k
        gen[name] = path
        scores = [r for r in read(folder / "scores.jsonl") if r["arm"] == k]
        calls = [r for r in read(folder / "calls.jsonl") if r["arm"] == k]
        assert len(scores) == 140 and sorted(r["id"] for r in scores) == sorted(
            protocol["ids"]
        )
        assert all(
            r.get("model", protocol["judge"]) == protocol["judge"] for r in calls
        )
        cache[name] = {r["id"]: r["content_scores"] for r in scores}
        for p in [
            folder / "config.json",
            folder / "calls.jsonl",
            folder / "scores.jsonl",
        ]:
            inputs[str(p)] = sha(p)
    assert len(gen) == 8
    res = []
    prompts = {}
    for a, d in gen.items():
        v = load(d / "verified.json")
        f = d / "generate/responses.jsonl"
        assert sha(f) == v["sha256"] and v["updates"] == 105
        inputs[str(f)] = sha(f)
        for i, (r, u) in enumerate(zip(read(f), pub, strict=True)):
            assert r["id"] == u["id"] and r["prompt"] == prompts.setdefault(
                i, r["prompt"]
            )
            if i not in info["people"]:
                continue
            z = labels[i, a]
            assert r["content"] == z["text"]
            q = extract(u["public"])[0]
            old = fields(u["public"][1]["content"])[1]["可引用历史"]
            good = {
                t.splitlines()[0][1:-1] for t in old if t.endswith("结果: 正确")
            } - {q}
            refs = set(re.findall(r"\[(\d+)\]", z["text"])) - {q}
            valid = bool(refs) and refs <= good
            values = vector(cache[a].get(r["id"]))
            res.append(
                dict(
                    **z,
                    i=i + 1,
                    id=r["id"],
                    qid=q,
                    arm=a,
                    additional=a in NEW,
                    backed=valid,
                    refs=sorted(refs),
                    good=sorted(good),
                    cap=len(r["tokens"]) == 192,
                    score=values.tolist() if values is not None else None,
                )
            )
    res.sort(key=lambda r: (r["i"], r["arm"]))
    assert (
        len(res) == 288
        and len({r["qid"] for r in res}) == 13
        and all(v == 8 for v in Counter(r["id"] for r in res).values())
    )
    write(out / "responses.jsonl", res)
    meta = {
        "protocol": protocol,
        "old": archive["files"],
        "source": inputs,
        "blind": sha(root / "blind01/manifest.json"),
        "code": sha(Path(__file__)),
        "rows": len(res),
        "sha": sha(out / "responses.jsonl"),
        "people": info["people"],
        "requests": 0,
    }
    (out / "verified.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), "utf8"
    )
    print(Counter(r["flag"] for r in res), sum(not r["score"] for r in res))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
