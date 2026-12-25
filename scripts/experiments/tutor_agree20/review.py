"""Verify archived original responses, issue only anonymous decks, and bind quotes."""

import hashlib
import random
import re
import shutil

from tokenizers import Tokenizer

from ..tutor_readout20.audit import bind_hash
from ..tutor_readout20.audit import verify as check_response
from . import (
    DEV,
    ROOT,
    SAMPLE,
    SEED,
    SRC,
    TOK,
    TOTAL,
    N,
    dump,
    freeze,
    lines,
    log,
    rows,
    sha,
    signed,
    stage,
)
from .panel import document, load


def validate_code(code, quote, reason, answer):
    if not re.fullmatch("[EPDU][ncfw]", code):
        raise ValueError("Unknown code")
    main, sub = code
    if (
        (sub == "c" and main not in "ED")
        or (main == "D" and sub != "c")
        or (sub == "w" and main != "E")
    ):
        raise ValueError("Inconsistent mathematical/disclosure code")
    if len(reason.strip()) < 4:
        raise ValueError("A short substantive reason is required")
    if not answer.strip():
        if not (code == "Un" and quote == "<空>"):
            raise ValueError("Unmarked blank")
    elif not quote.strip() or quote not in answer:
        raise ValueError("Exact continuous excerpt is required")


def obtain(path, dev, enc):
    """Check the transport return, fixed developer input, text, tokens and trajectory."""
    from ..tutor_loss20.history_review import verified

    replies, receipt = verified(path)
    assert len(replies) == len(dev) == 140
    assert sha(path / "payload/dev.jsonl") == sha(DEV)
    assert [v["id"] for v in replies] == [v["id"] for v in dev]
    ret = path / "return.tar"
    if ret.is_file():
        from . import read

        with ret.open("rb") as src:
            archive = hashlib.file_digest(src, "sha256").hexdigest()
        assert read(path / "returned.json")["archive"] == archive
        receipt["archive"] = archive
    for ans, x in zip(replies, dev, strict=True):
        check_response(ans, x, enc)
    receipt["dev_sha"] = sha(DEV)
    return replies, receipt


def create(occurrences, known, seed):
    unique = {}
    mapping = []
    for r in occurrences:
        key = bind_hash(r["q"], r["answer"])
        blind = {k: r[k] for k in ("question", "calculation", "answer")}
        if key not in known:
            assert unique.setdefault(key, blind) == blind
        else:
            assert known[key]["q"] == r["q"]
        mapping.append(
            {k: r[k] for k in ("group", "ix", "ordinal", "q")} | {"key": key}
        )
    keys = sorted(unique)
    random.Random(seed).shuffle(keys)
    page = [{"j": j, **unique[k]} for j, k in enumerate(keys, 1)]
    index = {key: j for j, key in enumerate(keys, 1)}
    for r in mapping:
        r["j"] = index.get(r["key"])
    return page, mapping


def open_deck(folder):
    meta = signed(folder, "issued.json")
    assert meta["sample"] == sha(SAMPLE / "frozen.json")
    page = rows(folder / "blind.jsonl")
    link = rows(folder / "private_index.jsonl")
    assert len(page) == meta["new"] and len(link) == N * len(meta["groups"])
    assert [x["j"] for x in page] == list(range(1, len(page) + 1))
    assert all(set(x) == {"j", "question", "calculation", "answer"} for x in page)
    assert set(meta["groups"]) == {r["group"] for r in link}
    assert len({(r["group"], r["ix"]) for r in link}) == len(link)
    assert {r["j"] for r in link if r["j"] is not None} == set(range(1, len(page) + 1))
    for r in link:
        if r["j"] is not None:
            assert bind_hash(r["q"], page[r["j"] - 1]["answer"]) == r["key"]
    return meta, page, link


def chain(last, check_head=False):
    """Only the second reviewer's previous signed records are read here."""
    previous = last
    all_labels = {}
    all_records = []
    all_groups = set()
    tracked = set()
    while previous != "-":
        if previous in tracked:
            raise ValueError("Cyclic lock chain")
        tracked.add(previous)
        sealed = stage(previous)
        lock = signed(sealed, "locked.json")
        folder = stage(lock["deck"])
        assert sha(folder / "issued.json") == lock["deck_hash"]
        meta, page, idx = open_deck(folder)
        assert not set(meta["groups"]) & all_groups
        all_groups.update(meta["groups"])
        labels = rows(sealed / "labels.jsonl")
        assert len(labels) == len(page) == lock["n"]
        for y, blind in zip(labels, page, strict=True):
            assert y["j"] == blind["j"]
            assert y["key"] == bind_hash(y["q"], blind["answer"])
            validate_code(
                y["main"] + y["disclosure"], y["excerpt"], y["reason"], blind["answer"]
            )
            assert y["key"] not in all_labels
            all_labels[y["key"]] = y
        all_records = idx + all_records
        previous = meta["previous"]
        if previous != "-":
            assert meta["previous_sha"] == sha(stage(previous) / "locked.json")
    if check_head and {p.parent.name for p in ROOT.glob("*/locked.json")} != tracked:
        raise ValueError("Continue from the latest sealed batch")
    assert len(all_records) == len(all_groups) * N
    assert set(all_labels) == {x["key"] for x in all_records}
    return all_labels, all_records, all_groups


def deal(dest, groups, previous):
    from ..tutor_loss20.history_review import JOBS

    assert 3 <= len(groups) <= 6 and len(set(groups)) == len(groups)
    assert all(k in JOBS for k in groups)
    known, _, used = chain(previous, True)
    assert not used.intersection(groups) and len(used) + len(groups) <= TOTAL
    assert TOTAL - len(used) - len(groups) not in (1, 2)
    dev, math, sample = load()
    tokenizer = Tokenizer.from_file(str(TOK))
    records = []
    receipts = {}
    for name in groups:
        path = JOBS[name]
        answers, proof = obtain(path, dev, tokenizer)
        receipts[name] = {"folder": str(path), **proof}
        for sel in sample:
            i = sel["ix"]
            assert answers[i]["id"] == sel["id"] and dev[i]["id"] == sel["id"]
            records.append(
                {
                    "group": name,
                    "ix": i,
                    "ordinal": i + 1,
                    "q": sel["q"],
                    "question": document(dev[i]),
                    "calculation": math[sel["q"]],
                    "answer": answers[i]["content"],
                }
            )
    seed = SEED + len(used)
    page, mapping = create(records, known, seed)
    lines(dest / "blind.jsonl", page)
    lines(dest / "private_index.jsonl", mapping)
    dump(dest / "private_receipts.json", receipts)
    shutil.copyfile(SRC / "review.py", dest / "review.py")
    (dest / "header.tsv").write_text(
        "# " + sha(dest / "blind.jsonl") + "\n", encoding="utf8"
    )
    ensure = freeze(
        dest,
        "issued.json",
        [
            "blind.jsonl",
            "private_index.jsonl",
            "private_receipts.json",
            "header.tsv",
            "review.py",
        ],
        new=len(page),
        groups=groups,
        previous=previous,
        previous_sha=sha(stage(previous) / "locked.json") if previous != "-" else None,
        seed=seed,
        sample=sha(SAMPLE / "frozen.json"),
    )
    open_deck(dest)
    log(dest, "issued", count=len(page), receipt=ensure)
    print({"pending": len(page), "header": "# " + sha(dest / "blind.jsonl")})


def display(folder, first, last):
    _, page, _ = open_deck(folder)
    if not 1 <= first <= last <= len(page):
        raise ValueError("Invalid range")
    for r in page[first - 1 : last]:
        print("\n稿", r["j"])
        print(r["question"])
        print("独立验算", r["calculation"])
        print(r["answer"] if r["answer"].strip() else "<空>")


def annotate(page, index, raw, sha256):
    source = raw.splitlines()
    if len(source) != 1 + len(page) or source[0] != "# " + sha256:
        raise ValueError("Deck or row count mismatch")
    links = {r["j"]: r for r in index if r["j"] is not None}
    results = []
    for j, (line, x) in enumerate(zip(source[1:], page, strict=True), 1):
        data = line.split("\t")
        if len(data) != 4 or data[0] != str(j) or x["j"] != j:
            raise ValueError(f"Row mismatch at {j}")
        _, code, quote, why = data
        try:
            validate_code(code, quote, why, x["answer"])
        except ValueError as error:
            raise ValueError(f"Invalid row {j}: {error}") from error
        rec = links[j]
        assert rec["key"] == bind_hash(rec["q"], x["answer"])
        results.append(
            {
                "j": j,
                "q": rec["q"],
                "key": rec["key"],
                "main": code[0],
                "disclosure": code[1],
                "excerpt": quote,
                "reason": why,
            }
        )
    assert len(results) == len({x["key"] for x in results})
    return results


def lock(dest, deck, annotations):
    meta, page, index = open_deck(deck)
    known, _, used = chain(meta["previous"], True)
    assert not used.intersection(meta["groups"])
    assert {r["key"] for r in index if r["j"] is None} <= known.keys()
    shutil.copyfile(annotations, dest / "review.tsv")
    labels = annotate(
        page,
        index,
        (dest / "review.tsv").read_text("utf-8-sig"),
        sha(deck / "blind.jsonl"),
    )
    assert not {r["key"] for r in labels}.intersection(known)
    lines(dest / "labels.jsonl", labels)
    total = len(known) + len(labels)
    groups = len(used) + len(meta["groups"])
    receipt = freeze(
        dest,
        "locked.json",
        ["review.tsv", "labels.jsonl"],
        n=len(labels),
        deck=deck.name,
        deck_hash=sha(deck / "issued.json"),
        unique=total,
        groups=groups,
        sample=sha(SAMPLE / "frozen.json"),
    )
    log(dest, "second_labels_sealed", receipt=receipt, n=len(labels))
    print(
        {
            "sealed": len(labels),
            "total_unique": total,
            "appearances": N * groups,
            "receipt": receipt,
        }
    )
