"""Recount from raw evidence. Compare against a sibling replay."""

from pathlib import Path
from collections import Counter
from hashlib import sha256
import json, sys


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def load(f):
    return json.loads(f.read_text("utf8"))


def read(f):
    return list(map(json.loads, f.read_text("utf8").splitlines()))


def run(out, replay):
    out.mkdir()
    u = out.parent
    assert replay.resolve() != u.resolve()
    same = {}
    delta = {}
    for stage in (
        "raw02",
        "smoke01",
        "fit01",
        "eval01",
        "induce01",
        "held01",
        "review01",
        "switch01",
    ):
        for f in (u / stage).rglob("*.json*"):
            name = f.relative_to(u).as_posix()
            g = replay / name
            if digest(f) == digest(g):
                same[name] = digest(f)
            else:
                if name == "raw02/manifest.json":
                    a, b = load(f), load(g)
                    assert b.pop("script") == digest(
                        Path(__file__).with_name("extract.py")
                    )
                    a.pop("script")
                    assert a == b
                    delta[name] = "script digest only"
                else:
                    assert f.read_text("utf8") == g.read_text("utf8").replace(
                        replay.name, u.name
                    )
                    delta[name] = "run path only"
    assert len(same) + len(delta) == 73
    panel = read(u / "review01/graded.jsonl")
    raw = read(u / "held01/review.jsonl")
    assert [(r["q"], r["code"], r["t"]) for r in panel] == [
        (r["q"], r["code"], r["t"]) for r in raw
    ]
    roles = [r for r in panel if r["found"].get("role")]
    assert Counter(r["label"] for r in panel) == dict(E=91, G=89, U=15)
    assert len(roles) == 19 and all(r["label"] == "E" for r in roles)
    old = read(u / "eval01/main.jsonl")
    assert sum(t["grade"] is None for t in old) == 11
    confirms = {}
    for k in ["keep", "role", "live3", "fixed3", "extra", "total"]:
        swaps = read(u / "switch01" / k / "old.jsonl")
        assert len({(t["i"], t["j"]) for t in swaps}) == len(swaps) == 700
        diff = []
        for r in swaps:
            pos = (r["i"] - 1) * 6
            a, b = old[pos], old[pos + r["j"]]
            assert a["i"] == b["i"] == r["i"]
            assert r["grade"] == (b if r["swap"] else a)["grade"]
            if r["swap"]:
                diff.append(b["grade"] - a["grade"])
        confirms[k] = sum(diff) / 700
        assert load(u / "switch01/summary.json")[k]["old"]["delta"] == [confirms[k]] * 2
    cycles = {}
    for k in ("1216", "42", "314", "2718", "2026"):
        groups = load(u / f"fit01/{k}/cycles.json")
        allq = [q for b in groups for x in ("discovery", "check") for q in b[x]]
        assert len(set(allq)) == len(allq)
        cycles[k] = []
        for b in groups:
            by = [
                {(q, o) for q, o, y in b["learn"][s]["pairs"] if y}
                for s in ("live", "fixed")
            ]
            assert len(by[0]) == len(by[1])
            cycles[k].append([len(by[0] & by[1]), len(by[0])])
    results = dict(
        replay=str(replay),
        identical=same,
        changes=delta,
        matched_conflicts=cycles,
        score=confirms,
        source=digest(Path(__file__)),
    )
    (out / "check.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), "utf8"
    )
    print(len(same), delta, confirms)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
