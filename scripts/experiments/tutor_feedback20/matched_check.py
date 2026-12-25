"""Independent local checks of same-draft, same-open-review-instruction probes."""

import math
import re
from collections import Counter

from ..dk_teacher128.inputs import validate
from . import lines, read, rows, sha
from .audit import paired, summary, validate_slot
from .core import ARMS, digest
from .matched_inputs import PINS
from .panel import LocalTokenizer
from .qualify import additional_views, qualify


def quoted(text, key):
    if not key:
        return False
    fields = re.split("[｜|]", text, maxsplit=2)
    if len(fields) != 3:
        return False
    return key in re.findall(r"\[\s*(\d+)\s*\]", fields[1])


def extras_summary(data, proof, smoke):
    extra = ("self_open", "dk_redacted", "self_redacted")
    report, _ = summary(data, smoke, arms=ARMS + extra)
    n = len(data)
    flagged = [x for x in data if x["eligible"] and x["slot"]]
    both = [x for x in flagged if x["self_kind"] == x["dk_kind"] == "used"]
    report.update(
        go_fit=False,
        source="dk_teacher128_20261220_r1/draft01/result/draft.jsonl",
        draft_count=n,
        dk_new_calls=0,
        self_open_count=n,
        open_status={k: Counter(x[k + "_kind"] for x in data) for k in ("self", "dk")},
        used_both=sum(x["dk_kind"] == x["self_kind"] == "used" for x in data),
        dk_topics=Counter(x["topic"] for x in proof if x["accepted"]),
        flag_topics=Counter(x["dk_topic"] for x in flagged if x["dk_topic"]),
        flagged_status={
            k: Counter(x[k + "_kind"] for x in flagged) for k in ("self", "dk")
        },
        flagged_same_quote_id={
            k: sum(x[k + "_quoted_selected"] for x in flagged) for k in ("self", "dk")
        },
        flag_overlap_used=len(both),
        comparisons={},
    )
    for subset, items in (("flagged", flagged), ("flagged_both_used", both)):
        report["comparisons"][subset] = {}
        for arm, ref in (
            ("dk_old", "self_open"),
            ("live", "dk_old"),
            ("live", "self_open"),
            ("self_redacted", "self_open"),
            ("dk_redacted", "dk_old"),
        ):
            stats = {
                k: paired(items, arm, k, n, not smoke, ref)
                for k in ("p_next", "p_id", "p_actual_id")
            }
            report["comparisons"][subset][arm + "_minus_" + ref] = stats
    return report


def matched_check(job, cfg, report):
    tok = LocalTokenizer()
    n = cfg["n"]
    assert report["n"] == n and cfg["stage"] == "probe" and cfg["study"] == "matched"
    inputs = read(job / "inputs.json")
    assert inputs["matched"]["proof"] == sha(job / "review_proof.jsonl")
    assert inputs["matched"]["pins"] == PINS and inputs["old_quote_hits"] == 74
    assert sha(job / "payload/draft.jsonl") == PINS["draft01/result/draft.jsonl"]
    assert sha(job / "payload/open_jobs.json") == PINS["review/jobs.json"]
    draft = rows(job / "payload/draft.jsonl")[:n]
    jobs = read(job / "payload/open_jobs.json")[:n]
    fit = rows(job / "payload/fit.jsonl")[:n]
    proof = rows(job / "review_proof.jsonl")[:n]
    base = rows(job / "paired.jsonl")
    case = rows(job / "cases.jsonl")[:n]
    outputs = rows(job / "result/reviews.jsonl")
    assert len(base) == len(outputs) == n
    for i, (r, j, y, v, b, c, z) in enumerate(
        zip(fit, jobs, draft, proof, base, case, outputs, strict=True)
    ):
        assert i == z["i"] == b["i"] == v["i"] == c["i"]
        assert b["id"] == z["id"] == v["id"] == r["id"] == y["id"] == c["id"]
        assert (
            z["draft_sha"] == v["draft_tokens"] == digest(y["tokens"]) == c["token_sha"]
        )
        assert y["content"] == c["draft"] == tok.decode(y["tokens"], True)
        assert tok.decode(y["tokens"]) == c["response"]
        assert z["slot"] == c["slot"]
        assert (
            z["prompt"] == tok.prompt(j) and digest(z["prompt"]) == v["open_prompt_sha"]
        )
        assert "\n教学稿：\n" + y["content"] + "\n" in j[1]["content"]
        seq = z["tokens"]
        assert 0 < len(seq) <= 192 and not set(seq[:-1]).intersection((151643, 151645))
        stopped = seq[-1] in (151643, 151645)
        assert stopped or len(seq) == 192
        assert z["finish"] == ("stop" if stopped else "length")
        assert z["text"] == tok.decode(seq[:-1] if stopped else seq).strip()
        assert z["kind"] == qualify(z["text"], y["content"], z["finish"])
        okay = (
            z["finish"] == "stop"
            and not any(h in z["text"] for h in ("<|im_", "<|endoftext|>"))
            and validate(z["text"], y["content"])
        )
        assert (z["kind"] == "used") == okay
        assert qualify(v["review_text"], y["content"], v["review_finish"]) == v["kind"]
        assert (
            v["accepted"] == (b["route"]["dk_old"] == "dk_old") == bool(c["old_review"])
        )
        if v["accepted"]:
            assert c["old_review"] == v["review_text"]
        extra = additional_views(r, c["old_review"], z["text"] if okay else "")
        assert set(extra) == set(z["values"])
        for arm in ("self_open", "dk_redacted", "self_redacted"):
            b["route"][arm] = arm if arm in extra else "baseline"
            if arm not in extra:
                b["mean_log"][arm] = b["mean_log"]["baseline"]
                if b["slot"]:
                    b[arm] = b["baseline"]
                continue
            score = z["values"][arm]
            assert score["prompt"] == tok.prompt(extra[arm])
            assert score["n"] == len(y["tokens"]) and math.isfinite(score["mean_log"])
            validate_slot(score["slot"], c["slot"])
            b["mean_log"][arm] = score["mean_log"]
            if b["slot"]:
                loc = score["slot"]
                b[arm] = dict(
                    p_next=loc["p_next"],
                    p_sample=loc["p_sample"],
                    p_id=loc["p_id"],
                    p_actual_id=loc["p_actual_id"],
                    top_good=int(loc["winner"] in c["slot"]["good"]),
                )
        b.update(
            dk_kind=v["kind"],
            self_kind=z["kind"],
            dk_topic=v["topic"],
            dk_quoted_selected=v["accepted"]
            and quoted(v["review_text"], c["claim"]["selected"]),
            self_quoted_selected=okay and quoted(z["text"], c["claim"]["selected"]),
            dk_text=v["review_text"],
            self_text=z["text"],
            draft=y["content"],
        )
    if not (job / "sources.jsonl").exists():
        lines(job / "sources.jsonl", base)
    assert rows(job / "sources.jsonl") == base
    return extras_summary(base, proof, cfg["smoke"])
