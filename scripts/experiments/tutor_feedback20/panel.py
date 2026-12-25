"""Bind the actual 128 trajectories, official split IDs, card chronology and public prompts."""

from __future__ import annotations

from collections import Counter

from tokenizers import Tokenizer

from ..dk_teacher128 import MATCH, load, qid
from ..dk_teacher128.evidence import evidence, labels
from ..dk_teacher128.inputs import validate
from . import ANCHOR, BASE, BUNDLE, DK, INPUTS, PANEL, RAW, dump, lines, read, rows, sha
from .core import add_notice, card_data, digest, inspect_claim, placement, review_chat


class LocalTokenizer:
    def __init__(self):
        assert sha(ANCHOR) == INPUTS[ANCHOR]
        self.engine = Tokenizer.from_file(str(ANCHOR))

    def encode(self, text):
        return self.engine.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip=False):
        return self.engine.decode(ids, skip_special_tokens=skip)

    def prompt(self, chat):
        assert [m["role"] for m in chat] == ["system", "user"]
        return self.encode(
            "".join(
                f"<|im_start|>{a['role']}\n{a['content']}<|im_end|>\n" for a in chat
            )
            + "<|im_start|>assistant\n"
        )


def origins(dev):
    source = RAW / ("dev_prompts.jsonl" if dev else "sft_legacy.jsonl")
    assert sha(source) == INPUTS[source]
    ls = rows(source)
    by = {x["sample_id"]: x["messages"][1]["content"] for x in ls}
    assert len(ls) == len(by)
    return by


def bind():
    assert __debug__
    for p, h in INPUTS.items():
        assert sha(p) == h, str(p)
    plan = read(DK / "plan.json")
    assert plan["parent"] == BASE and plan["panel"] == sha(PANEL)
    panel = read(PANEL)
    orig, dev = load()
    fit = rows(BUNDLE / "fit.jsonl")
    assert rows(BUNDLE / "dev.jsonl") == dev
    assert [{k: r[k] for k in f} for r, f in zip(orig, fit, strict=True)] == fit
    assert (
        sha(MATCH / "manifest.json")
        == "38621e9b2813a16ad89723948519c979c69026e6417cfff6aabdc37022da0736"
    )
    assert (
        sha(MATCH / "sft420.jsonl") == read(MATCH / "manifest.json")["hashes"]["sft420"]
    )
    train = rows(MATCH / "sft420.jsonl")
    assert len(train) == len({x["id"] for x in train}) == 420
    assert (
        len(fit) == len(set(panel["fit"])) == 128
        and [x["id"] for x in fit] == panel["fit"]
    )
    assert set(panel["fit"]) <= {x["id"] for x in train}
    assert len(dev) == len(set(panel["dev"])) == 140 and {x["id"] for x in dev} == set(
        panel["dev"]
    )
    assert not {x["id"].split("|")[0] for x in train} & {
        x["id"].split("|")[0] for x in dev
    }
    assert not {qid(x) for x in train} & {qid(x) for x in dev}
    assert all(set(x) == {"id", "public", "prediction"} for x in dev)
    return fit, dev


def prepare_panel(out, stage, smoke):
    fit, dev = bind()
    tok = LocalTokenizer()
    old = rows(DK / "feedback.jsonl")
    reviews = rows(DK / "feedback_source.jsonl")
    drafts = rows(DK / "draft.jsonl")
    joint = rows(DK / "joint01/result/rollouts.jsonl")
    lookup = origins(False)
    if stage == "matched":
        from .matched_inputs import verify_archive

        matched_sources = verify_archive(out, fit, drafts, reviews, tok)
    cases, probe = [], []
    for i, (r, old_r, review, draft, y) in enumerate(
        zip(fit, old, reviews, drafts, joint, strict=True)
    ):
        assert r["id"] == old_r["id"] == review["id"] == draft["id"] == y["id"]
        assert all(r[k] == old_r[k] for k in ("id", "public", "prediction", "content"))
        assert r["public"][0] == r["teacher"][0]
        assert r["teacher"][1]["content"].startswith(r["public"][1]["content"])
        assert review["used"] == (r["teacher"] != old_r["teacher"])
        if review["used"]:
            assert validate(review["text"], draft["content"])
            assert old_r["teacher"][1]["content"].endswith(review["text"])
        assert y["prompt"] == draft["prompt"] == tok.prompt(r["public"])
        assert y["teacher"] == tok.prompt(r["teacher"])
        assert y["gold"] == tok.encode(r["content"]) + [151645]
        if stage == "matched":
            y = dict(y, tokens=draft["tokens"], response=tok.decode(draft["tokens"]))
            assert y["response"].removesuffix("<|im_end|>") == draft["content"]
        assert y["response"] == tok.decode(y["tokens"])
        ev = evidence(r, lookup[r["id"]])
        assert ev["later"] == 0
        claim = inspect_claim(r, y["response"])
        slot = placement(claim, y["response"], y["tokens"], tok.encode, tok.decode)
        assert len(y["tokens"]) <= 192 and y["tokens"]
        teacher_ids = {}
        chats = {"baseline": r["teacher"], "dk_old": old_r["teacher"]}
        if claim["positive"]:
            chats["notice"] = add_notice(r["teacher"], claim)
        if claim["eligible"]:
            chats["generic"] = add_notice(r["teacher"], claim, True)
        for label, chat in chats.items():
            t = tok.prompt(chat)
            assert len(t) + len(y["tokens"]) < 32768
            teacher_ids[label] = digest(t)
        assert claim["qid"] == qid(r)
        cases.append(
            dict(
                i=i,
                id=r["id"],
                claim=claim,
                slot=slot,
                same_time=ev["same"],
                later=ev["later"],
                history=labels(r, ev, y["response"]),
                draft=draft["content"],
                response=y["response"],
                review_used=review["used"],
                old_quote_hits=review["used"]
                and validate(review["text"], y["response"]),
                old_review=review["text"] if review["used"] else "",
                teacher_sha=teacher_ids,
                prompt_sha=digest(y["prompt"]),
                token_sha=digest(y["tokens"]),
                critic_sha=digest(tok.prompt(review_chat(claim))),
            )
        )
        probe.append(
            dict(
                id=r["id"],
                tokens=y["tokens"],
                text=y["response"],
                prompt=y["prompt"],
                teacher=y["teacher"],
                dk=old_r["teacher"] if review["used"] else None,
            )
        )
    assert sum(x["review_used"] for x in cases) == 74
    lines(out / "cases.jsonl", cases)
    by = origins(True)
    dev_rows = []
    for i, (r, a) in enumerate(
        zip(dev, rows(DK / "joint01/result/responses.jsonl"), strict=True)
    ):
        assert a["id"] == r["id"] and a["prediction"] == r["prediction"]
        assert tok.prompt(r["public"]) == a["prompt"]
        ev = evidence(r, by[r["id"]])
        assert ev["later"] == 0
        card_data(r)
        dev_rows.append(
            dict(
                i=i,
                id=r["id"],
                qid=qid(r),
                prediction=r["prediction"],
                prompt_sha=digest(a["prompt"]),
                same_time=ev["same"],
            )
        )
    lines(out / "dev_manifest.jsonl", dev_rows)
    lines(out / "payload/fit.jsonl", fit)
    if stage in ("probe", "matched"):
        lines(out / "payload/trajectories.jsonl", probe)
    elif stage == "fit":
        lines(out / "payload/dev.jsonl", dev)
    else:
        raise ValueError(stage)
    audit = dict(
        fit=len(cases),
        fit_questions=len({qid(r) for r in fit}),
        active=4 if smoke else len(cases),
        dev=len(dev_rows),
        dev_questions=len({qid(r) for r in dev}),
        fit_same_time=sum(x["same_time"] > 0 for x in cases),
        dev_same_time=sum(x["same_time"] > 0 for x in dev_rows),
        later=0,
        split_id_overlap=0,
        split_current_qid_overlap=0,
        old_used=74,
        old_quote_hits=sum(x["old_quote_hits"] for x in cases),
        by_status=Counter(x["claim"]["truth"] for x in cases),
        eligible=sum(x["claim"]["eligible"] for x in cases),
        eligible_slots=sum(
            x["claim"]["eligible"] and x["slot"] is not None for x in cases
        ),
        no_slots=sum(x["slot"] is None for x in cases),
        sample_order=digest([x["id"] for x in cases]),
        inputs={str(p): h for p, h in INPUTS.items()},
    )
    if stage == "matched":
        assert audit["old_quote_hits"] == 74
        audit["matched"] = matched_sources
    dump(out / "inputs.json", audit)
    return audit
