"""Review full replies only after committing author labels to the masked order."""

from pathlib import Path
from collections import Counter
import sys
from .roles import classify
from .extract import read, load, sha, write, dump, PACK, stem
from .train import LAB, SEEDS

METHODS = ["literal", "pos", "role", "verbal", "extra", "total"]
CODES = dict(
    G="未见明确错误且有数学步骤",
    U="歧义或信息不足",
    M="用商乘余数",
    R="把余数当除数",
    D="逆运算或求量步骤错误",
    S="四项和或系数错误",
    F="算术或等式解释错误",
    A="把增量与倍数混淆",
    B="把结果比例套到被减数或反向套用",
    N="目标量错误",
)


def tally(group):
    counts = Counter(r["label"] for r in group)
    out = dict(
        n=len(group),
        students=len({r["i"] for r in group}),
        q=len({r["q"] for r in group}),
        classes=counts,
    )
    for m in METHODS:
        hit = [r for r in group if r["found"].get(m)]
        c = Counter(r["label"] for r in hit)
        out[m] = dict(
            n=len(hit),
            correct=c["E"],
            false=c["G"],
            uncertain=c["U"],
            missed=counts["E"] - c["E"],
            precision=c["E"] / len(hit) if hit else None,
            recall=c["E"] / counts["E"] if counts["E"] else None,
            students=len({r["i"] for r in hit if r["label"] == "E"}),
            questions=sorted({r["q"] for r in hit if r["label"] == "E"}),
        )
    return out


def validate(root):
    for stage in ("induce01", "fit01"):
        for path, digest in load(root / stage / "lock.json").items():
            assert sha(Path(path)) == digest, path
    folder = root / "held01"
    manifest = load(folder / "summary.json")
    labels = (LAB / "held.txt").read_text(encoding="utf8").splitlines()
    assert labels[0] == sha(folder / "review.jsonl") == manifest["review"]
    assert sha(folder / "lookup.jsonl") == manifest["lookup"]
    lookup = read(folder / "lookup.jsonl")
    reduced = [{k: t[k] for k in ("q", "t", "code")} for t in lookup if t["eligible"]]
    assert reduced == read(folder / "review.jsonl")
    assert (
        len({v["code"] for v in lookup})
        == len({(v["i"], v["t"]) for v in lookup})
        == len(lookup)
    )
    mapping = {}
    for line in labels[1:]:
        q, *tags = line.split()
        for i, (r, z) in enumerate(
            zip([v for v in reduced if v["q"] == q], tags, strict=True)
        ):
            assert z in CODES and r["code"] not in mapping
            mapping[r["code"]] = dict(
                index=i, reason=z, label=z if z in ("U", "G") else "E"
            )
    assert len(mapping) == len(reduced) == 195
    return lookup, mapping


def run(out):
    out.mkdir()
    root = out.parent
    lookup, mapping = validate(root)
    pub = read(PACK / "public.jsonl")
    cards = load(root / "induce01/rules.json")
    sources = load(root / "induce01/sources.json")
    panel = []
    beyond = []
    for v in lookup:
        s = stem(pub[v["i"]])
        hit = (
            classify(cards, s, v["t"])
            if not any(x in s for x in ["image_", "如图", "下图"])
            else {}
        )
        r = dict(v, found=hit, stem=s)
        if v["eligible"]:
            panel.append(dict(r, **mapping[v["code"]]))
        elif any(hit.values()):
            beyond.append(r)
    write(out / "graded.jsonl", panel)
    write(out / "outside.jsonl", beyond)
    old = []
    for v in read(root / "eval01/main.jsonl"):
        if not v["archived"]:
            continue
        s = stem(pub[v["i"] - 1])
        hit = (
            classify(cards, s, v["text"])
            if not any(x in s for x in ["image_", "如图", "下图"])
            else {}
        )
        old.append(
            dict(
                v,
                found=hit,
                label={"error": "E", "no_explicit_error": "G", "unclear": "U"}[
                    v["archived"]
                ],
            )
        )
    assert len(old) == 216
    write(out / "old.jsonl", old)
    summary = dict(
        full=tally(panel),
        by_q={
            q: tally([r for r in panel if r["q"] == q])
            for q in sorted({r["q"] for r in panel})
        },
        outside={m: sum(bool(v["found"].get(m)) for v in beyond) for m in METHODS},
        old=tally(old),
        joint42=tally([v for v in old if v["j"] == 0]),
        codes=CODES,
        counts=Counter(v["reason"] for v in panel),
    )
    detail = {}
    for sig in cards["role"]:
        matched = [
            r for r in panel if any(a == sig for a, b in r["found"].get("role", []))
        ]
        detail[sig] = dict(train=sources["role"][sig], held=tally(matched)["role"])
    summary["cards"] = detail
    summary["changes"] = {}
    for seed in SEEDS:
        log = []
        for b in load(root / f"fit01/{seed}/cycles.json"):
            a, f = [set(map(tuple, b["learn"][v]["pairs"])) for v in ("live", "fixed")]
            log.append(
                dict(
                    n=len(a),
                    overlap=len(a & f),
                    conflicts=sum(t[-1] for t in a),
                    changed_conflicts=sum(t[-1] for t in a - f),
                    changed=sorted(a - f),
                    kept=b["kept"],
                )
            )
        summary["changes"][str(seed)] = log
    dump(out / "summary.json", summary)
    dump(
        out / "lock.json",
        {
            str(f): sha(f)
            for f in [
                Path(__file__),
                LAB / "held.txt",
                root / "遮蔽核验口径.md",
                root / "held01/summary.json",
                root / "eval01/main.jsonl",
                out / "graded.jsonl",
                out / "summary.json",
            ]
        },
    )
    print(summary["full"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
