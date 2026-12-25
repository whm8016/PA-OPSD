"""Rank strictly earlier question IDs without opening references or using outcomes."""

import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import pairwise, zip_longest

from ..diagnoser_evidence.evidence import fields
from ..dk_teacher128 import read, rows, sha
from ..opd_evolver.conditional_memory import stem
from ..tutor_harness20.design import parse_history
from . import CARDS, METHODS, PANEL, PINS, RAW, SPLITS, STATIC


@dataclass(frozen=True)
class Item:
    q: str
    when: datetime
    pos: int
    body: str


def project(line, original):
    # Decode exactly the ID and the first two messages, skipping training assistant
    # content, diagnosis fields, teacher notes and any privileged message.
    decoder = json.JSONDecoder()
    key, tag = ("sample_id", "messages") if original else ("id", "public")
    prefix = '{"' + key + '": '
    assert line.startswith(prefix)
    uid, _ = decoder.raw_decode(line, len(prefix))
    flag = '"' + tag + '": ['
    ix = line.index(flag) + len(flag)
    system, end = decoder.raw_decode(line, ix)
    assert line[end : end + 2] == ", "
    msg, _ = decoder.raw_decode(line, end + 2)
    assert system["role"] == "system" and msg["role"] == "user"
    data = msg["content"]
    marker = "\n\n### MEMORY QUERIES" if original else "\n预测诊断"
    assert marker in data
    return uid, data.split(marker, 1)[0]


def load_projected(split):
    ids = read(PANEL)[split]
    assert len(ids) == len(set(ids)) == (128 if split == "fit" else 140)
    cards = {}
    with CARDS[split].open(encoding="utf8") as f:
        for line in f:
            uid, text = project(line, False)
            assert uid not in cards
            cards[uid] = text
    assert set(cards) == set(ids) and (split == "dev" or list(cards) == ids)
    by_id = {}
    with RAW[split].open(encoding="utf8") as f:
        for line in f:
            uid, _ = json.JSONDecoder().raw_decode(line, len('{"sample_id": '))
            assert uid not in by_id
            by_id[uid] = project(line, True)[1] if uid in cards else None
    assert len(by_id) == (420 if split == "fit" else 140) and set(cards) <= by_id.keys()
    for uid, card in cards.items():
        yield uid, by_id[uid], card


def structural():
    # Whitelisted static metadata from the existing item-only table. Never read
    # student states, answer keys, worked formulas, or image-derived solutions.
    table = {}
    for x in rows(STATIC):
        m = x["math"]
        table[x["question_id"]] = (
            (m["op"], m["goal_key"], m["condition"])
            if m and not x["has_image"]
            else None
        )
    assert len(table) == 7652
    return table


def form_relation(new, old):
    if not new or not old or new[0] != old[0]:
        return (0, 0, 0)
    return (1, int(bool(new[1]) and new[1] == old[1]), int(new[2] == old[2]))


def public_history(raw, card):
    current, history = parse_history(raw)
    head, record = card.split("\n学情记录\n", 1)
    assert head == "当前题\n" + current
    q = fields(current)
    current_item = Item(
        q["qid"], q["date"], 0, current.split("\n", 1)[1].rsplit("\n时间: ", 1)[0]
    )
    visible = {}
    for slot, s in enumerate(json.loads(record)["可引用历史"], 1):
        old = fields(s)
        assert old["qid"] != current_item.q and old["date"] < current_item.when
        positions = [
            i
            for i, (qid, body, t, r) in enumerate(history, 1)
            if s == f"[{qid}]\n{body}\n时间: {t}\n结果: {r}"
        ]
        assert positions
        visible.setdefault(old["qid"], []).append(
            {"slot": slot, "positions": positions}
        )
    events = [
        Item(k, datetime.fromisoformat(t), i, body)
        for i, (k, body, t, _) in enumerate(history, 1)
    ]
    assert len(events) == 199
    return current_item, events, visible


def eligible(now, events, blocked):
    byid = {}
    counts = Counter()
    for x in events:
        if x.when >= now.when:
            counts["same" if x.when == now.when else "future"] += 1
        elif x.q == now.q:
            counts["current"] += 1
        elif x.q in blocked:
            counts["visible"] += 1
        else:
            counts["eligible_events"] += 1
            if x.q in byid:
                assert x.body == byid[x.q].body
                counts["repeats"] += 1
            if x.q not in byid or (x.when, -x.pos) > (byid[x.q].when, -byid[x.q].pos):
                byid[x.q] = x
    assert sum(counts.values()) - counts["repeats"] == len(events)
    assert len(byid) == counts["eligible_events"] - counts["repeats"]
    return sorted(byid.values(), key=lambda x: x.pos), dict(counts)


@lru_cache(maxsize=10000)
def features(q, body):
    raw = f"[{q}]\n{body}"
    assert "\n时间: " not in raw and "\n结果: " not in raw
    return frozenset(fields(raw)["concepts"]), Counter(pairwise(stem(raw)))


def rank(now, pool, table):
    """Existing tag and BM25 rules over the deduplicated, card-excluded pool."""
    assert all(x.when < now.when and x.q != now.q for x in pool)
    assert len({x.q for x in pool}) == len(pool)
    tags, terms = features(now.q, now.body)
    df = Counter()
    stats = []
    for x in pool:
        ot, words = features(x.q, x.body)
        df.update(words.keys())
        stats.append((x, ot, words))
    n = len(pool)
    length = sum(w.total() for _, _, w in stats) / max(n, 1)
    byid = {x.q: x for x in pool}
    scores = {}
    for x, ot, words in stats:
        norm = 1.2 * (0.25 + 0.75 * words.total() / max(1, length))
        bm = sum(
            math.log1p((n - df[t] + 0.5) / (df[t] + 0.5))
            * words[t]
            * 2.2
            / (words[t] + norm)
            for t in sorted(terms.keys() & words.keys())
        )
        overlap = len(tags & ot) / max(1, len(tags | ot))
        scores[x.q] = {
            "position": x.pos,
            "when": x.when.isoformat(),
            "tags": overlap,
            "bm25": bm,
            "relation": list(form_relation(table[now.q], table[x.q])),
        }
    recent = [x.q for x in sorted(pool, key=lambda x: (x.when, -x.pos), reverse=True)]
    topical = {}
    for k in ("tags", "bm25"):
        topical[k] = sorted(
            [i for i in recent if scores[i][k] > 0], key=lambda i: -scores[i][k]
        )
    alt = list(
        dict.fromkeys(
            q
            for pair in zip_longest(topical["bm25"], topical["tags"])
            for q in pair
            if q is not None
        )
    )
    topics = dict(topical, alternating=alt)
    orders = {"recent": recent}
    for k, priority in topics.items():
        orders[k] = list(dict.fromkeys(priority + recent))
    orders["formula"] = sorted(
        orders["alternating"], key=lambda i: scores[i]["relation"], reverse=True
    )
    assert list(orders) == list(METHODS)
    assert all(len(v) == len(byid) and set(v) == byid.keys() for v in orders.values())
    return scores, orders, {k: len(v) for k, v in topics.items()}


def replay():
    for p, h in PINS.items():
        assert sha(p) == h, p
    table = structural()
    full = {}
    for split in SPLITS:
        packet = []
        for j, (uid, raw, card) in enumerate(load_projected(split), 1):
            current, events, visible = public_history(raw, card)
            pool, boundary = eligible(current, events, set(visible))
            scores, order, coverage = rank(current, pool, table)
            assert not (set(scores) & set(visible)) and current.q not in scores
            packet.append(
                {
                    "id": uid,
                    "ordinal": j,
                    "current": current.q,
                    "cutoff": current.when.isoformat(),
                    "visible": visible,
                    "boundary": boundary,
                    "math": table[current.q] is not None,
                    "raw_coverage": coverage,
                    "candidates": scores,
                    "ranking": order,
                }
            )
        assert len({x["id"].split("|")[0] for x in packet}) == len(packet)
        full[split] = packet
    for field in ["id", "current"]:
        a, b = ({r[field] for r in full[k]} for k in SPLITS)
        assert not a & b
    assert not (
        {x["id"].split("|")[0] for x in full["fit"]}
        & {x["id"].split("|")[0] for x in full["dev"]}
    )
    return full
