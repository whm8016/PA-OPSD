"""Content-only curation. No training or dev scoring."""

from pathlib import Path
import json, hashlib, re

BASE = Path("outputs/pa_opsd")
R = BASE / "clean420_20261222_r1"
AUD = BASE / "gold_content420_20261222_r1"
PANEL = BASE / "matched420_bupt_20261215_r1/panel01"
SRC = PANEL / "inputs/sft420.jsonl"
PIN = "8e4abd5ffa92d43ebf096c43294dc808ecb62a452824e94dce02a2557800dbca"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def textsha(t):
    return hashlib.sha256(t.encode()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        yield from map(json.loads, f)


def dump(p, v):
    t = p.with_suffix(p.suffix + ".part")
    with t.open("x", encoding="utf8") as f:
        json.dump(v, f, ensure_ascii=False, indent=2)
    t.rename(p)


def lines(p, items):
    with p.open("x", encoding="utf8", newline="\n") as f:
        for v in items:
            print(json.dumps(v, ensure_ascii=False), file=f)


def source():
    if sha(SRC) != PIN:
        raise ValueError("source changed")
    return list(rows(SRC))


def edits():
    # Only import completed lines, no automatic recovery of missing or conflicted IDs.
    result = {}
    for p in sorted(R.glob("edit_?.txt")) + sorted(R.glob("patch_??.txt")):
        seen = set()
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            idx, ids, why, content = [x.strip() for x in line.split("|")]
            k = int(idx)
            if k in seen or not (1 <= k <= 420 and why and content):
                raise ValueError((p, k))
            if (k in result) != p.name.startswith("patch"):
                raise ValueError((p, k))
            seen.add(k)
            result[k] = dict(
                i=k,
                refs=[] if ids == "-" else re.split("[,，]", ids),
                why=why,
                content=content,
                file=p.name,
            )
    return result
