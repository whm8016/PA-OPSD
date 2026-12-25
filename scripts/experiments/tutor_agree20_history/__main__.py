"""Separate, local historical readings. The 18-group manifest and seal chain are read-only."""
import argparse
import shutil
import traceback
from pathlib import Path

from tokenizers import Tokenizer

from ..tutor_agree20 import (DEV, N, O, SAMPLE, SEED, SRC, TOK, TOTAL, dump, freeze,
                             lines, log, read, rows, sha, signed, stage)
from ..tutor_agree20.panel import document, load
from ..tutor_agree20.review import (annotate, bind_hash, chain, check_response,
                                     create, display, open_deck)

ROOT = O / "tutor_agree20_history_20261220_r1"
DATA = O / "dk_teacher128_20261220_r1"
ANCHOR = "lock03"
ANCHOR_SHA = "07d02f0c53e23cfadf850be450a99c89fb7962df18cb529ba950f9c8b3dd93eb"
SAMPLE_SHA = "0dd2111f5b2750b73f6a28bf84dc37c64e8cfd219f3e492181f05ef037950c47"
REVIEW_SHA = "17deca53f83990f6ddd3137b0e6e4e1cc1e71728ec91344a9936b7291decbadb"
TEACHER = "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008"
JOBS = {
    "h0": ("joint", "a0f0b96d4696870f8ab69b4932c862f8b98f3124122a7d17787e146fe7d06931"),
    "hc": ("continue", "faece28101db8f5457d760d2ee64415a64a11400b68541d989d547ee63981384"),
    "hd": ("demo", "e1910ca06646fc231571fe008049d3f7c38a37b9dd76e3bc607d653e12da3cd6"),
    "hf": ("feedback", "5754bd82683525d4515655299bb4c11b06185190c330eb6651b2fe7184a73b49"),
}
SHUFFLE = SEED + 1000
HERE = Path(__file__)
PLAN = HERE.with_name("README.md")


def folder(name):
    # Never create any file below the primary study's output root.
    return ROOT / stage(name).name


def base():
    assert TOTAL == 18 and N == 24 and stage("lock03").parent != ROOT
    assert sha(stage(ANCHOR)/"locked.json") == ANCHOR_SHA
    assert sha(SAMPLE/"frozen.json") == SAMPLE_SHA
    assert sha(SRC/"review.py") == REVIEW_SHA
    known, prior, groups = chain(ANCHOR, False)
    assert (len(known),len(prior),len(groups)) == (214,216,9)
    assert not groups.intersection(JOBS)
    return known


def transport(path, arm, digest):
    # Only the receipts, the public developer input and responses are accessible.
    files = ("payload/dev.jsonl","result/responses.jsonl","verified.json",
             "returned.json","result/done.json")
    hashes = {file: sha(path/file) for file in files}
    done, returned, accepted = [read(path/k) for k in ("result/done.json","returned.json","verified.json")]
    assert accepted["sha"] == digest == hashes["result/responses.jsonl"]
    assert accepted["arm"] == done["arm"] == arm and accepted["n"] == 140
    assert accepted["steps"] == done["steps"] == 32 and returned["exit"] == 0
    assert not done["smoke"] and done["seed"] == 42 and done["teacher"] == TEACHER
    for file in ("result/responses.jsonl","result/done.json"):
        assert returned["files"][file] == hashes[file]
    assert hashes["payload/dev.jsonl"] == sha(DEV)
    return hashes


def assemble():
    known = base()
    dev, calculations, selected = load()
    enc = Tokenizer.from_file(str(TOK))
    records, receipts = [], {}
    for group,(arm, digest) in JOBS.items():
        path = DATA/(arm+"01")
        receipts[group] = transport(path, arm, digest)
        answers = rows(path/"result/responses.jsonl")
        assert len(answers) == len(dev) == 140
        for a, p in zip(answers, dev, strict=True):
            assert set(a) == {"id","prediction","prompt","tokens","content"}
            assert set(p) == {"id","prediction","public"}
            check_response(a,p,enc)
        for sample in selected:
            i = sample["ix"]
            assert dev[i]["id"] == sample["id"] == answers[i]["id"]
            records.append(dict(group=group, ix=i, ordinal=i+1, q=sample["q"],
                                question=document(dev[i]), calculation=calculations[sample["q"]],
                                answer=answers[i]["content"]))
    page, index = create(records,known,SHUFFLE)
    assert len(index)==4*N and len({r["ix"] for r in index})==N
    assert all((r["key"] in known) == (r["j"] is None) for r in index)
    return page,index,receipts


def deal(dest):
    page,index,receipts=assemble()
    lines(dest/"blind.jsonl",page)
    lines(dest/"private_index.jsonl",index)
    dump(dest/"private_receipts.json",receipts)
    shutil.copyfile(HERE,dest/"branch.py")
    shutil.copyfile(PLAN,dest/"plan.md")
    header="# "+sha(dest/"blind.jsonl")
    (dest/"header.tsv").write_text(header+"\n", encoding="utf8")
    freeze(dest,"issued.json",["blind.jsonl","private_index.jsonl","private_receipts.json",
                               "branch.py","plan.md","header.tsv"],
           seed=SHUFFLE,groups=list(JOBS),previous=ANCHOR,previous_sha=ANCHOR_SHA,
           sample=SAMPLE_SHA,review=REVIEW_SHA,new=len(page),study="historical_only",
           total=4*N,training=0,api=0,official_scores=0)
    check_deck(dest)
    print(dict(pending=len(page),header=header))


def check_deck(dest):
    meta,page,index=open_deck(dest)
    assert meta["study"]=="historical_only" and meta["groups"]==list(JOBS)
    assert meta["previous"]==ANCHOR and meta["previous_sha"]==ANCHOR_SHA
    assert meta["seed"]==SHUFFLE and meta["sample"]==SAMPLE_SHA
    assert sha(HERE)==meta["files"]["branch.py"] and sha(PLAN)==meta["files"]["plan.md"]
    return page,index


def check_labels(known,labels,index):
    new={r["key"]:r for r in labels}
    assert len(new)==len(labels) and not new.keys() & known.keys()
    assert {r["key"] for r in index if r["j"] is not None}==new.keys()
    assert len(index)==N*len(JOBS)
    for entry in index:
        row=(known if entry["j"] is None else new)[entry["key"]]
        assert row["q"]==entry["q"]
        if entry["j"] is not None:
            assert row["j"]==entry["j"]
    return dict(occurrences=len(index),historical_unique=len({r["key"] for r in index}),
                reused=sum(r["j"] is None for r in index),new=len(labels))


def verify(dest):
    seal=signed(dest,"history_locked.json")
    deck=folder(seal["deck"])
    assert seal["deck_hash"]==sha(deck/"issued.json") and seal["anchor"]==ANCHOR_SHA
    page,index=check_deck(deck)
    assert (page,index,read(deck/"private_receipts.json"))==assemble()
    labels=annotate(page,index,(dest/"review.tsv").read_text("utf-8-sig"),sha(deck/"blind.jsonl"))
    assert rows(dest/"labels.jsonl")==labels
    stats=check_labels(base(),labels,index)
    assert stats==seal["counts"]
    return stats


def lock(dest,deck,tsv):
    page,index=check_deck(deck)
    assert (page,index,read(deck/"private_receipts.json"))==assemble()
    shutil.copyfile(tsv,dest/"review.tsv")
    labels=annotate(page,index,(dest/"review.tsv").read_text("utf-8-sig"),sha(deck/"blind.jsonl"))
    stats=check_labels(base(),labels,index)
    lines(dest/"labels.jsonl",labels)
    receipt=freeze(dest,"history_locked.json",["labels.jsonl","review.tsv"],counts=stats,
                   deck=deck.name,deck_hash=sha(deck/"issued.json"),anchor=ANCHOR_SHA,
                   sample=SAMPLE_SHA,study="historical_only",primary_groups=TOTAL,
                   groups=list(JOBS),training=0,api=0,official_scores=0)
    assert verify(dest)==stats
    print(dict(**stats,receipt=receipt))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser()
    cmds=parser.add_subparsers(dest="op",required=True)
    for name in ("deal","read","lock","verify"):
        cmd=cmds.add_parser(name)
        cmd.add_argument("stage")
        if name=="read":
            cmd.add_argument("first",type=int)
            cmd.add_argument("last",type=int)
        elif name=="lock":
            cmd.add_argument("deck")
            cmd.add_argument("tsv")
    opts=parser.parse_args()
    root=folder(opts.stage)
    if opts.op=="read":
        check_deck(root)
        display(root,opts.first,opts.last)
        return
    if opts.op=="verify":
        print(verify(root))
        return
    root.mkdir(parents=True,exist_ok=False)
    log(root,"start",command=opts.op)
    try:
        if opts.op=="deal":
            deal(root)
        else:
            assert Path(opts.tsv).name==opts.tsv and opts.tsv.endswith(".tsv")
            lock(root,folder(opts.deck),ROOT/opts.tsv)
        log(root,"done")
    except BaseException as e:
        log(root,"failed",error=type(e).__name__,trace=traceback.format_tb(e.__traceback__))
        raise


if __name__=="__main__":
    main()
