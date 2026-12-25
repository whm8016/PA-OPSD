"""D review: paired blinded complement with same-person exact-text reuse."""

import hashlib
import hmac
import re
import secrets
import shutil
import sys
from datetime import datetime

from .__main__ import (
    DEV,
    PINS,
    ROOT,
    SRC,
    TOK,
    O,
    Tokenizer,
    dump,
    lines,
    read,
    rows,
    select,
    sha,
    verify,
)
from .hold_lock import SOURCE

POOL = ROOT / "holddeck01"
PATHS = {
    "b0": "loss20_20261220_r1/b0_fit01",
    "select": "harness20_20261220_r1/select_fit01",
    "brief": "harness20_20261220_r1/brief_fit01",
}
PINS_D = {
    "b0": "6a0e7043fa1c899fe4348b04e0a9415dfdf2cf629b0b725eda8536c91f041d49",
    "select": "9f125e97f28bb3876bf74a3dafc3370f715be15b7aefde789afa438bb8311b9b",
}


def check(path, name):
    obj = read(path / "frozen.json")
    assert all(
        sha(path / n) == v
        for n, v in obj["files"].items()
        if name or n in {"cards.jsonl", "people.jsonl", "HOLD_PLAN.md"}
    )
    return obj


def data(arms, people):
    assert all(sha(p) == PINS[p] for p in (DEV, TOK))
    tok = Tokenizer.from_file(str(TOK))
    dev = select(DEV, set(people.values()))
    source = {}
    items = []
    for a in arms:
        job = O / ("tutor_" + PATHS[a])
        f = job / "result/responses.jsonl"
        ret = read(job / "returned.json")
        assert ret["exit"] == 0 and sha(f) == ret["files"]["result/responses.jsonl"]
        assert a not in PINS_D or sha(f) == PINS_D[a]
        source[a] = {
            "path": f.as_posix(),
            "raw": sha(f),
            "verified": sha(job / "verified.json"),
        }
        for k, x in select(f, set(dev)).items():
            verify(x, dev[k], tok)
            items.append((a, k, x))
    return source, items


def build(tag, earlier=None):
    assert sha(POOL / "frozen.json") == SOURCE
    check(POOL, False)
    people = {p["pid"]: p["id"] for p in rows(POOL / "people.jsonl")}
    people_id = {k: i for i, k in people.items()}
    assert len(people_id) == 116
    old = {}
    if earlier:
        check(earlier, True)
        for z in rows(earlier / "blind.jsonl"):
            old[(z["pid"], z["text"])] = z["key"]
    arms = ["brief"] if earlier else ["b0", "select"]
    source, items = data(arms, people)
    assert len(items) == len(arms) * 116
    salt = secrets.token_bytes(32)
    new = {}
    links = []
    for a, k, x in items:
        t = x["content"]
        pair = (people_id[k], t)
        if pair not in old:
            new[pair] = hmac.new(
                salt, (k + "\x00" + t).encode(), hashlib.sha256
            ).hexdigest()
        links.append({"tmp": pair, "pid": pair[0], "arm": a})
    keys = {k: f"{i:03}" for i, k in enumerate(sorted(new, key=new.get), 1)}
    blind = [{"pid": i, "key": n, "text": t} for (i, t), n in keys.items()]
    for v in links:
        pair = v.pop("tmp")
        v.update(key=old[pair] if pair in old else keys[pair], prior=pair in old)
    path = ROOT / tag
    path.mkdir(exist_ok=False)
    (path / "private").mkdir()
    (path / "private/salt").write_bytes(salt)
    lines(path / "blind.jsonl", blind)
    lines(path / "private/links.jsonl", links)
    for p in [
        POOL / "cards.jsonl",
        POOL / "people.jsonl",
        POOL / "HOLD_PLAN.md",
        SRC / "D_PLAN.md",
        SRC / "d_deal.py",
    ]:
        shutil.copy(p, path)
    dump(
        path / "frozen.json",
        {
            "time": datetime.now().astimezone().isoformat(),
            "count": len(blind),
            "arms": source,
            "n": 116,
            "people": len(items),
            "pool": SOURCE,
            "steps": 0,
            "api": 0,
            "earlier": earlier.name if earlier else None,
            "files": {
                p.relative_to(path).as_posix(): sha(p)
                for p in path.rglob("*")
                if p.is_file()
            },
        },
    )
    print(len(items), len(blind), sha(path / "frozen.json"))


if __name__ == "__main__":
    assert (
        __debug__
        and len(sys.argv) in (2, 3)
        and all(re.fullmatch(r"ddeck\w+", z) for z in sys.argv[1:])
    )
    build(sys.argv[1], ROOT / sys.argv[2] if len(sys.argv) == 3 else None)
