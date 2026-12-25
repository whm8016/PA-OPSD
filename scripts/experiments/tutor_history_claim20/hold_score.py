"""Replay the complement lock, verify the raw paired replies and resample whole problems."""

import hashlib
import hmac
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from .hold_deal import (
    ARMS,
    DEV,
    OFFICIAL,
    OLD,
    PIN,
    PINS,
    ROOT,
    SAMPLE,
    TOK,
    Tokenizer,
    dump,
    lines,
    read,
    ref,
    rows,
    select,
    sha,
    stamp,
    verify,
)
from .hold_lock import replay

LOCK = "453c4d8bbdfaf21fc91ce3e8a1955a56a39648d2bd8ecf58093aee3a0a91985f"
N, B, SEED = 116, 20000, 42


def evidence(source, marks):
    # Mapping must remain unread until the entire first review passes.
    assert sha(marks / "lock.json") == LOCK
    labels = {m["key"]: m for m in replay(source, marks)}
    manifest = read(source / "panel.json")
    assert sha(SAMPLE / "frozen.json") == manifest["original"]
    assert all(
        sha(SAMPLE / p) == h for p, h in read(SAMPLE / "frozen.json")["files"].items()
    )
    assert all(sha(p) == PINS[p] for p in (DEV, TOK, OFFICIAL))
    used = {x["id"] for x in read(SAMPLE / "panel.json")["selected"]}
    people = {x["pid"]: x["id"] for x in rows(source / "people.jsonl")}
    dev = {x["id"]: x for x in rows(DEV) if x["id"] not in used}
    assert list(people.values()) == list(dev) and len(dev) == N
    assert len(used) == 24 and len({k.split("||")[0] for k in used | set(dev)}) == 140
    off = select(OFFICIAL, set(dev), "_key")
    cards = {x["pid"]: x for x in rows(source / "cards.jsonl")}
    for i, k in people.items():
        header, body = dev[k]["public"][1]["content"].split("\n学情记录\n")
        c = cards[i]
        assert c["question"] == header == "当前题\n" + off[k]["question_info"]
        assert c["qid"] == ref(off[k]["question_info"])
        assert c["visible"] == json.JSONDecoder().raw_decode(body)[0]["可引用历史"]
        previous = off[k]["history_info"]
        before = [w for w in previous if stamp(w) < stamp(header)]
        same = [ref(w) for w in previous if stamp(w) == stamp(header)]
        assert len(before) + len(same) == 199 and same == c["same"]
        assert sorted(before, key=stamp, reverse=True) == c["prior"]
        assert all(w in before and ref(w) != c["qid"] for w in c["visible"])
    salt = (source / "private/salt").read_bytes()
    blind = {z["key"]: z for z in rows(source / "blind.jsonl")}
    order = [
        hmac.new(
            salt, (people[x["pid"]] + "\x00" + x["text"]).encode(), hashlib.sha256
        ).hexdigest()
        for x in blind.values()
    ]
    assert order == sorted(set(order))
    links = rows(source / "private/links.jsonl")
    assert Counter(x["key"] for x in links) == Counter(blind.keys())
    index = {(l["arm"], l["pid"]): l for l in links}
    assert len(index) == 2 * N
    tok = Tokenizer.from_file(str(TOK))
    results = []
    for arm, tag in ARMS.items():
        raw_file = OLD / tag / "result/responses.jsonl"
        ret = read(OLD / tag / "returned.json")
        assert (
            ret["exit"] == 0
            and sha(raw_file) == ret["files"]["result/responses.jsonl"] == PIN[arm]
        )
        raw = select(raw_file, set(dev))
        for i, k in people.items():
            lnk = index[arm, i]
            key = lnk["key"]
            z, m, c, answer = blind[key], labels[key], cards[i], raw[k]
            verify(answer, dev[k], tok)
            assert c["qid"] == m["qid"] and i == z["pid"] == m["pid"]
            assert z["text"] == answer["content"] and m["quote"] in z["text"]
            assert lnk["n"] == len(answer["tokens"])
            assert lnk["empty"] == (not bool(answer["content"].strip()))
            assert lnk["capped"] == (
                lnk["n"] == 192 and answer["tokens"][-1] not in (151643, 151645)
            )
            lookup = set(m["refs"])
            old = [w for w in c["prior"] if ref(w) in lookup]
            shown = [w for w in c["visible"] if ref(w) in lookup]
            assert all(w in old for w in shown)
            assert all(stamp(w) < stamp(c["question"]) for w in old)
            results.append(
                dict(
                    **m,
                    arm=arm,
                    n=lnk["n"],
                    empty=lnk["empty"],
                    capped=lnk["capped"],
                    image="image_" in c["question"],
                    text=z["text"],
                    visible=shown,
                    prior=old,
                    same=sorted(set(c["same"]) & lookup),
                )
            )
    return results


def measures(z):
    f = z["flags"]
    mention = "N" not in f
    d = z["D"]
    return {
        **{k: k in f for k in "DQRWVUHNPSBAGOXCYLITZK"},
        "mentions": mention,
        "no_S": "S" not in f,
        "wrong_only_praise_no_R": "P" in f and "R" not in f,
        "unsupported_other": "B" in f and "P" not in f,
        "no_success_known": "B" in f
        and not any(t.endswith("正确") for t in z["prior"]),
        "no_old_match": mention and not z["prior"],
        "candidates_outside": mention and bool(z["prior"]) and not z["visible"],
        "V_no_A_G": "V" in f and "G" not in f and "A" not in f,
        "V_G": "V" in f and "G" in f,
        "V_O": "V" in f and "O" in f,
        "explicit": bool(z["numbers"]),
        "square": bool(z["square"]),
        "mention_no_square": mention and not z["square"],
        "D_no_square": d and not z["square"],
        "D_no_id": d and "K" in f,
        "D_square": d and bool(z["square"]),
        "D_id": d and bool(z["numbers"]),
        "D_QR": "Q" in f and "R" in f,
        "D_text": d and not z["image"],
        "D_image": d and z["image"],
        "D_no_cap": d and not z["capped"],
        "conservative": z["conservative"],
        "expanded": z["expanded"],
        "empty": z["empty"],
        "capped": z["capped"],
    }


def compare(results):
    by = {(z["arm"], z["pid"]): z for z in results}
    metrics = list(measures(results[0]))
    ids = range(1, N + 1)
    grouped = []
    for i in ids:
        hc, hd = by["hc", i], by["hd", i]
        assert hc["qid"] == hd["qid"]
        grouped.append(
            {
                "pid": i,
                "qid": hc["qid"],
                "image": hc["image"],
                "hc_key": hc["key"],
                "hd_key": hd["key"],
                "hc_flags": hc["flags"],
                "hd_flags": hd["flags"],
                "hc": measures(hc),
                "hd": measures(hd),
            }
        )
    q = sorted({z["qid"] for z in grouped})
    assert len(q) == 76
    batch = np.array([q.index(z["qid"]) for z in grouped])
    size = np.bincount(batch)
    sampled = np.random.default_rng(SEED).integers(len(q), size=(B, len(q)))
    denominator = size[sampled].sum(1)
    stats = {}
    for k in metrics:
        hc, hd = [np.array([z[a][k] for z in grouped], dtype=int) for a in ARMS]
        counts = np.bincount(batch, weights=hd - hc)
        draws = counts[sampled].sum(1) / denominator
        low, high = np.quantile(draws, [0.025, 0.975])
        stats[k] = {
            "hc": int(hc.sum()),
            "hd": int(hd.sum()),
            "both": int((hc * hd).sum()),
            "neither": int(((1 - hc) * (1 - hd)).sum()),
            "new": int((hd > hc).sum()),
            "gone": int((hd < hc).sum()),
            "hd_minus_hc_pp": round(100 * float(np.mean(hd - hc)), 5),
            "low_pp": round(100 * float(low), 5),
            "high_pp": round(100 * float(high), 5),
        }
    return grouped, {
        "people": N,
        "clusters": len(q),
        "draws": B,
        "seed": SEED,
        "numpy": np.__version__,
        "order": q,
        "denominator_min_max": [int(denominator.min()), int(denominator.max())],
        "metrics": stats,
        "arms": ARMS,
    }


def run(source, marks, out):
    results = evidence(source, marks)
    grouped, summary = compare(results)
    out.mkdir(exist_ok=False)
    lines(out / "evidence.jsonl", results)
    lines(out / "paired.jsonl", grouped)
    dump(out / "summary.json", summary)
    shutil.copy(__file__, out)
    shutil.copy(Path(__file__).with_name("hold_lock.py"), out)
    dump(
        out / "verified.json",
        {
            "time": datetime.now().astimezone().isoformat(),
            "source": sha(source / "frozen.json"),
            "lock": LOCK,
            "raw": PIN,
            "people": N,
            "n": len(results),
            "api": 0,
            "steps": 0,
            "files": {p.name: sha(p) for p in out.iterdir()},
        },
    )
    for m in [
        "D",
        "Q",
        "R",
        "W",
        "V",
        "S",
        "G",
        "B",
        "P",
        "D_no_id",
        "conservative",
        "expanded",
    ]:
        print(m, summary["metrics"][m])


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 4
    assert all(
        re.fullmatch(p + r"\w+", z)
        for p, z in zip(
            ["holddeck", "holdmarks", "holdscore"], sys.argv[1:], strict=True
        )
    )
    run(*(ROOT / z for z in sys.argv[1:]))
