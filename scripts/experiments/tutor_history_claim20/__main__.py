"""Read only the locked 24 official cards, raw replies and strictly earlier events."""

import json, re, secrets, hmac, hashlib, sys, shutil
from pathlib import Path
from datetime import datetime
from collections import Counter
from tokenizers import Tokenizer
from ..tutor_readout20 import DEV, TOK, OFFICIAL, PINS, O, sha, read, rows, lines, dump
from ..tutor_agree20 import SAMPLE
from ..tutor_readout20.audit import verify

SRC = Path(__file__).parent
ROOT = O / "tutor_history_claim20_20261220_r1"
BASE = {"sft": "transfer/initial01", "b0": "loss/b0_fit01", "b1": "loss/b1_fit01"}
FLAG = set("WRQPGCAMF?NT")


def select(path, want, col="id"):
    picked = {}
    with path.open(encoding="utf8") as stream:
        for raw in stream:
            if any(s in raw for s in want):
                d = json.loads(raw)
                assert d[col] in want and d[col] not in picked
                picked[d[col]] = d
    assert set(picked) == want
    return picked


def stamp(s):
    return datetime.fromisoformat(s.rsplit("时间: ", 1)[1].splitlines()[0])


def ref(s):
    return re.fullmatch(r"\[(\d+)\]", s.splitlines()[0])[1]


def make(path, arms, previous=None):
    assert (
        sha(SAMPLE / "frozen.json")
        == "0dd2111f5b2750b73f6a28bf84dc37c64e8cfd219f3e492181f05ef037950c47"
    )
    assert all(
        sha(SAMPLE / k) == v for k, v in read(SAMPLE / "frozen.json")["files"].items()
    )
    sample = read(SAMPLE / "panel.json")["selected"]
    want = {s["id"] for s in sample}
    assert len(want) == len(sample) == 24 and len({s["q"] for s in sample}) == 21
    assert all(sha(p) == PINS[p] for p in [DEV, TOK, OFFICIAL])
    tok = Tokenizer.from_file(str(TOK))
    dev = select(DEV, want)
    off = select(OFFICIAL, want, "_key")
    cards = {}
    people = []
    for n, s in enumerate(sample, 1):
        k = s["id"]
        head, payload = dev[k]["public"][1]["content"].split("\n学情记录\n")
        assert (
            head == "当前题\n" + off[k]["question_info"]
            and s["q"] == ref(head.split("\n", 1)[1])
            and "image_" not in head
        )
        old = off[k]["history_info"]
        now = stamp(head)
        assert len(old) == 199 and all(stamp(t) <= now for t in old)
        prior = sorted([t for t in old if stamp(t) < now], key=stamp, reverse=True)
        shown = json.JSONDecoder().raw_decode(payload)[0]["可引用历史"]
        assert all(t in prior and ref(t) != s["q"] for t in shown)
        assert all(t.rsplit("结果: ", 1)[1] in {"正确", "错误"} for t in prior)
        cards[k] = dict(
            pid=n,
            question=head,
            visible=shown,
            prior=prior,
            same=[ref(t) for t in old if stamp(t) == now],
        )
        people.append(dict(pid=n, **s))
    hidden = path / "private"
    hidden.mkdir()
    lines(hidden / "people.jsonl", people)
    lines(path / "cards.jsonl", list(cards.values()))
    oldkeys = {}
    offset = 0
    if previous:
        for deck in previous:
            check = read(deck / "lock.json")
            assert (
                sha(deck / "blind.jsonl") == check["blind"]
                and sha(deck / "marks.jsonl") == check["marks"]
            )
            assert sha(deck / "cards.jsonl") == sha(path / "cards.jsonl")
            for z in rows(deck / "blind.jsonl"):
                oldkeys[(z["pid"], z["text"])] = z["key"]
                offset = max(offset, int(z["key"]))
    links = []
    new = {}
    sources = {}
    secret = secrets.token_bytes(32)
    (hidden / "salt").write_bytes(secret)
    for arm, folder in arms.items():
        name, tag = folder.split("/")
        stage = O / f"tutor_{name}20_20261220_r1" / tag
        p = stage / "result/responses.jsonl"
        ret = read(stage / "returned.json")
        assert ret["exit"] == 0 and sha(p) == ret["files"]["result/responses.jsonl"]
        sources[arm] = [str(p), sha(p)]
        for k, t in select(p, want).items():
            verify(t, dev[k], tok)
            x = cards[k]
            body = t["content"]
            identity = (x["pid"], body)
            if identity not in oldkeys:
                new[identity] = hmac.new(
                    secret, (k + "\x00" + body).encode(), hashlib.sha256
                ).hexdigest()
            ids = set(re.findall(r"[\[【]\s*(\d+)\s*[\]】]", body)) - {
                ref(x["question"].split("\n", 1)[1])
            }
            outside = ids - {ref(t) for t in x["visible"]}
            recover = outside & {ref(t) for t in x["prior"]}
            links.append(
                dict(
                    pid=x["pid"],
                    arm=arm,
                    text=body,
                    refs=sorted(ids),
                    outside=sorted(outside),
                    recover=sorted(recover),
                    absent=sorted(outside - recover),
                    n=len(t["tokens"]),
                    empty=not body.strip(),
                )
            )
    blind = []
    for pos, z in enumerate(sorted(new, key=new.get), offset + 1):
        oldkeys[z] = f"{pos:03}"
        blind.append(dict(key=f"{pos:03}", pid=z[0], text=z[1]))
    for x in links:
        x["key"] = oldkeys[(x["pid"], x.pop("text"))]
    lines(hidden / "links.jsonl", links)
    lines(path / "blind.jsonl", blind)
    assert len(links) == len(arms) * 24
    dump(
        path / "frozen.json",
        dict(
            sample=sha(SAMPLE / "frozen.json"),
            arms=sources,
            people=24,
            questions=21,
            added=len(blind),
            earlier=[z.name for z in previous or ()],
            api=0,
            steps=0,
            inputs={str(p): sha(p) for p in [DEV, OFFICIAL, TOK]},
            files={
                f.relative_to(path).as_posix(): sha(f)
                for f in path.rglob("*")
                if f.is_file()
            },
        ),
    )
    print(len(links), len(blind), offset + 1, offset + len(blind))


def lock(deck):
    cfg = read(deck / "frozen.json")
    assert all(sha(deck / p) == v for p, v in cfg["files"].items())
    data = {x["key"]: x for x in rows(deck / "blind.jsonl")}
    notes = []
    for s in (deck / "marks.tsv").read_text("utf8").splitlines():
        k, flags, quote, reason = s.split("\t")
        assert flags and set(flags) <= FLAG and len(set(flags)) == len(flags) and reason
        assert (quote and quote in data[k]["text"]) or (
            not data[k]["text"] and not quote
        ), (k, quote)
        notes.append(
            dict(key=k, pid=data[k]["pid"], flags=flags, quote=quote, reason=reason)
        )
    assert {t["key"] for t in notes} == set(data)
    lines(deck / "marks.jsonl", notes)
    dump(
        deck / "lock.json",
        dict(
            marks=sha(deck / "marks.jsonl"),
            blind=sha(deck / "blind.jsonl"),
            input=sha(deck / "marks.tsv"),
            n=len(data),
            claims=len(notes),
        ),
    )


def join(deck, out):
    all_decks = [ROOT / v for v in read(deck / "frozen.json")["earlier"]] + [deck]
    items = []
    pool = {}
    tags = {}
    for d in all_decks:
        v = read(d / "lock.json")
        assert (
            sha(d / "blind.jsonl") == v["blind"]
            and sha(d / "marks.jsonl") == v["marks"]
        )
        assert all(sha(d / p) == h for p, h in read(d / "frozen.json")["files"].items())
        for y in rows(d / "blind.jsonl"):
            pool[y["key"]] = y
        for t in rows(d / "marks.jsonl"):
            tags.setdefault(t["key"], []).append(t)
        for x in rows(d / "private/links.jsonl"):
            k = x["key"]
            assert pool[k]["pid"] == x["pid"]
            flags = set("".join(e["flags"] for e in tags[k]))
            problem = bool(flags & set("WRQ"))
            guessing = bool(flags & set("GCA"))
            primary = (
                "冲突"
                if problem
                else "无记录"
                if "M" in flags
                else "无过程依据"
                if guessing
                else "可支持或未断言"
            )
            items.append(
                dict(
                    **x,
                    text=pool[k]["text"],
                    flags="".join(sorted(flags)),
                    problem=problem,
                    guessing=guessing,
                    primary=primary,
                    evidence=tags[k],
                )
            )
    stats = {}
    for name in dict.fromkeys(x["arm"] for x in items):
        subset = [x for x in items if x["arm"] == name]
        assert len({x["pid"] for x in subset}) == len(subset) == 24
        stats[name] = dict(
            n=24,
            primary=dict(Counter(x["primary"] for x in subset)),
            **{
                k: sum(bool(x[k]) for x in subset)
                for k in (
                    "problem",
                    "guessing",
                    "refs",
                    "outside",
                    "recover",
                    "absent",
                    "empty",
                )
            },
            **{k: sum(k in x["flags"] for x in subset) for k in sorted(FLAG)},
        )
    out.mkdir(exist_ok=False)
    lines(out / "records.jsonl", items)
    dump(out / "counts.json", stats)
    dump(
        out / "verified.json",
        dict(
            n=len(items),
            unique=len(pool),
            api=0,
            steps=0,
            locks={d.name: sha(d / "lock.json") for d in all_decks},
            files={p.name: sha(p) for p in out.iterdir()},
        ),
    )
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    mode, name, *args = sys.argv[1:]
    assert __debug__ and re.fullmatch("[a-z0-9_]+", name)
    d = ROOT / name
    if mode == "deal":
        d.mkdir(exist_ok=False, parents=True)
        for p in (SRC / "__main__.py", SRC / "PLAN.md"):
            shutil.copyfile(p, d / p.name)
        make(
            d,
            BASE if not args else dict(z.split("=") for z in args[1:]),
            [ROOT / z for z in args[0].split(",")] if args else None,
        )
    elif mode == "lock":
        lock(d)
    elif mode == "join":
        join(d, ROOT / args[0])
    else:
        raise ValueError(mode)
