"""Seal exact excerpts and blind judgments before running the source join."""

import re
import shutil

from ..dk_teacher128 import dump, lines, read, rows, sha
from .__main__ import OUT, RULE, checked


def locked(deck, path):
    manifest = read(checked(deck, "manifest.json"))
    assert manifest["sha"] == sha(checked(deck, "deck.jsonl")) and manifest[
        "judgment"
    ] == sha(RULE)
    w = read(checked("witness01", "bind.json"))
    assert (
        w["deck"] == deck
        and w["questions"] == sha(checked(deck, "questions.json"))
        and w["answers"] == sha(checked("witness01", "answers.json"))
    )
    docs = rows(checked(deck, "deck.jsonl"))
    ls = path.read_text("utf8").splitlines()
    assert (
        ls[0] == "# " + manifest["sha"]
        and len(ls) == len(docs) + 1 == manifest["unique"] + 1
    )
    labels = []
    for i, (x, line) in enumerate(zip(docs, ls[1:], strict=True), 1):
        assert set(x) == {"j", "question", "statement", "text"}
        j, klass, quote, why = line.split("\t")
        assert x["j"] == int(j) == i and re.fullmatch("[EDUP][ncfw]", klass)
        main, reveal = klass
        assert quote in x["text"] and len(quote) >= 4 and len(why) >= 6
        if main == "D":
            assert reveal == "c"
        if reveal == "w":
            assert main == "E"
        if reveal == "c":
            assert main in ("E", "D")
        labels.append(
            dict(
                j=i,
                question=x["question"],
                main=main,
                disclosure=reveal,
                excerpt=quote,
                reason=why,
            )
        )
    return labels, dict(
        board=deck,
        sha=manifest["sha"],
        source=sha(path),
        witness=sha(checked("witness01", "answers.json")),
        rule=sha(RULE),
        n=len(labels),
        api=0,
    )


def run(cmd, d, *args):
    if cmd == "lock":
        name, label = args
        assert re.fullmatch("[A-Za-z0-9_]+[.]tsv", label)
        shutil.copyfile(OUT / label, d / "review.tsv")
        fixed, contract = locked(name, d / "review.tsv")
        lines(d / "labels.jsonl", fixed)
        dump(d / "manifest.json", dict(contract, labels=sha(d / "labels.jsonl")))
        print(
            "Locked",
            contract["n"],
            "source-hidden judgments at",
            sha(d / "labels.jsonl"),
        )
    else:
        from .compare import run as assess

        assess(cmd, d, *args)
