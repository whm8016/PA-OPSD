"""Fixed interventions on the original student-facing replies, evaluation only."""

import re, sys
from collections import Counter
from pathlib import Path
from statistics import mean
from ..tutor_handoff.pack import ROOT, G, load, dump, digest, write, rows, salt
from ..tutor_handoff.prepare import code, BUNDLE

H = ROOT / "tutor_handoff_20261216_r1"
LAB = Path("data/pa_opsd/tutor_patch_20261216")
ARMS = ("original", "fix", "wording")


def edit(s, t):
    prev = list(range(len(t) + 1))
    for i, a in enumerate(s, 1):
        u = [i]
        for j, b in enumerate(t, 1):
            u.append(min(1 + prev[j], 1 + u[-1], prev[j - 1] + int(a != b)))
        prev = u
    return prev[-1]


def vary(text, operations):
    spans = []
    for old, a, b in operations:
        assert len({old, a, b}) == 3 and min(map(len, (old, a, b))) > 0
        occ = list(re.finditer(re.escape(old), text))
        assert occ, old
        for item in occ:
            spans.append(
                dict(l=item.start(), r=item.end(), original=old, fix=a, wording=b)
            )
    spans.sort(key=lambda s: s["l"])
    result = {}
    for arm in ARMS:
        cursor = 0
        body = ""
        for o in spans:
            assert cursor <= o["l"]
            body += text[cursor : o["l"]] + o[arm]
            cursor = o["r"]
        result[arm] = body + text[cursor:]
    assert result["original"] == text and len(set(result.values())) == 3
    for z in result.values():
        assert re.findall(r"\[\d+\]", z) == re.findall(r"\[\d+\]", text)
        assert text.splitlines()[0][:15] == z[:15]
        assert text.count("\n") == z.count("\n")
    return result, spans


def run(out):
    out.mkdir()
    from tokenizers import Tokenizer

    tok = Path(".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tok))
    for f, h in load(H / "prep01/manifest.json")["hashes"].items():
        assert digest(Path(f)) == h
    cfg = load(H / "prep01/config.json")
    assert digest(BUNDLE / "gold.jsonl") == cfg["gold"]
    assert cfg["upstream"] == "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    assert cfg["scorer"] == digest(BUNDLE / "upstream/compute_ai_tutor_eval_metrics.py")
    edits = load(LAB / "changes.json")
    err = {
        r["i"]: r
        for r in rows(H / "verify02/cases.jsonl")
        if r["arm"] == "joint42" and r["e"]
    }
    assert len(edits) == len(err) == 38 and sorted(r[0] for r in edits) == sorted(err)
    source = rows(G / "generate/responses.jsonl")
    known = rows(H / "grade01/paired.jsonl")
    plan = []
    texts = []
    for i, label, extent, why, *P in edits:
        r = err[i]
        x = source[i - 1]
        assert r["t"] == x["content"] and cfg["ids"][i - 1] == x["id"]
        outputs, spans = vary(r["t"], P)
        stats = {}
        actions = {}
        for m, t in outputs.items():
            h = code(x["id"], t)
            if m == "original":
                assert known[i - 1]["actions"]["full"] == h
            stats[m] = dict(
                chars=len(t),
                tokens=len(tokenizer.encode(t, add_special_tokens=False).ids),
                distance=edit(r["t"], t),
            )
            actions[m] = h
            texts.append(dict(id=x["id"], i=i, hash=h, content=t, score=None))
        plan.append(
            dict(
                i=i,
                q=r["q"],
                stem=r["stem"],
                e=r["e"],
                d=r["d"],
                category=label,
                extent=extent,
                note=why,
                stats=stats,
                spans=spans,
                actions=actions,
            )
        )
    assert len({r["q"] for r in plan}) == 33 and len({x["hash"] for x in texts}) == 114
    write(out / "plan.jsonl", plan)
    write(out / "texts.jsonl", sorted(texts, key=lambda x: salt(1216, x["hash"])))
    dump(out / "config.json", cfg)
    files = [
        Path(__file__),
        LAB / "changes.json",
        out.parent / "研究约定.md",
        H / "verify02/cases.jsonl",
        H / "grade01/paired.jsonl",
        H / "prep01/manifest.json",
        G / "generate/responses.jsonl",
        BUNDLE / "gold.jsonl",
        BUNDLE / "upstream/compute_ai_tutor_eval_metrics.py",
        tok,
        out / "plan.jsonl",
        out / "texts.jsonl",
        out / "config.json",
    ]
    summary = {
        m: {
            k: mean(r["stats"][m][k] for r in plan)
            for k in ("chars", "distance", "tokens")
        }
        for m in ARMS
    }
    print(summary)
    print(Counter(r["extent"] for r in plan))
    dump(
        out / "manifest.json",
        dict(n=len(texts), means=summary, hashes={str(f): digest(f) for f in files}),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
