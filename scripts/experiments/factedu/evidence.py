"""Read-only LongTutor evidence. No corrected texts, review labels or solution keys."""

import re
import unicodedata

from ..dk_teacher128 import O, PANEL, R as AUTHOR, card, header, qid, read, rows, sha
from ..dk_teacher128.evidence import date, raw, result

FIT = O / "main24_20261221_r1/equal_fit02/payload/fit.jsonl"
POOL = O / "grounded_opd_bupt_20261215_r1/uniform/config.json"
DEV = O / "matched420_bupt_20261215_r1/panel01/inputs/dev.jsonl"
WINDOWS = raw / "sft_legacy.jsonl"
SOURCE = AUTHOR / "demo_source.jsonl"
EXPERT = AUTHOR / "joint.jsonl"
DELIM = "\n教师备课（不照抄）\n"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def weak_options(item):
    """Do not infer performance from placeholders or indistinguishable choices."""
    if item["type"] not in ("单选", "多选"):
        return False
    choices = [
        re.sub(r"[\s$]", "", unicodedata.normalize("NFKC", text))
        for text in (item.get("options") or {}).values()
    ]
    return (
        len(set(choices)) < len(choices)
        or len(choices) < 2
        or any(not s or re.search("选我|查看答案|点击|跳过|提交", s) for s in choices)
    )


def visible_event(block, bank):
    key = block.splitlines()[0].strip("[]")
    question = block.split("\n", 1)[1].rsplit("\n时间: ", 1)[0]
    item = bank[key]
    require(item["content"] in question, "question bank mismatch")
    require(result(block) in ("正确", "错误"), "invalid score")
    return dict(id=key, question=question, time=date(block),
                correct=None if weak_options(item) else result(block) == "正确")


def extract(i, row, source, current, previous, sequence, bank):
    """Check one aligned sample against the learner's XES sequence and raw prompt.

    current and previous are the current block and ordered history from LongTutor.
    sequence is the raw XES row of (question ID, binary result, UTC milliseconds).
    Only exact displayed events pass into the returned history.
    """
    from ..grounded42.origin import event

    require(__debug__, "XES parser needs assertions enabled")
    require(header(row) == "当前题\n" + current, "current prompt mismatch")
    window = [event(block) for block in [*previous, current]]
    starts = [
        j for j, attempt in enumerate(sequence)
        if attempt == window[0] and sequence[j:j + len(window)] == window
    ]
    require(len(starts) == 1, "ambiguous or missing XES window")
    key, _, cutoff = window[-1]
    require(all(t <= cutoff for _, _, t in window[:-1]), "future event")
    history = []
    for block in card(row)["可引用历史"]:
        old_key, _, when = event(block)
        require(block in previous and old_key != key and when < cutoff,
                "unverified or ineligible displayed event")
        record = visible_event(block, bank)
        if len({score for k, score, t in window if k == old_key and t == when}) > 1:
            record["correct"] = None
        history.append(record)
    require(len({(h["id"], h["time"]) for h in history}) == len(history),
            "ambiguous displayed event")
    public = row["public"]
    teacher = row["teacher"]
    require(len(public) == len(teacher) == 2 and public[0] == teacher[0],
            "teacher system mismatch")
    prefix, notes = teacher[1]["content"].split(DELIM)
    require(prefix == public[1]["content"] and notes.strip(), "teacher prefix mismatch")
    strategy = prefix.rsplit("\n教学策略：", 1)[1].splitlines()[0]
    require("\n预测诊断：" + row["prediction"] + "\n" in prefix, "prediction mismatch")
    now = visible_event(current, bank)
    return dict(i=i, sid=row["id"], qid=key, time=now["time"], correct=now["correct"],
                question=now["question"], history=history, demo=row["content"], notes=notes,
                source=source, strategy=strategy, prediction=row["prediction"])


def build() -> list[dict]:
    """Reproduce the fixed 128-person input in fit order. Run from the repository root."""
    from ..grounded42.origin import FILE, META, by_user, unpack

    pins = {
        FIT: "645c4b9a78d50ae6cca9cfdd4f2f48fc61f5da7de27174e6734dc516ebf48cd0",
        PANEL: "6b9a8ee41a4de3d38c22afc970d298b7d1864a1c2053e341bdbca14d51c4ae26",
        POOL: "ff992ab7ebdcdc8c26fc16fdeaa0b4b510b4c0f378ff28048c33b9ac417ff9a0",
        DEV: "49f71a9be049c7c2ca789c0c3ddc17c47199ab50cdf0a9bcfebd760c7c42b76d",
        SOURCE: "0c3538b0e5a56172e0e5d2038dbe939458c08f64b8e8f699b0233a22a038bc1e",
        EXPERT: "ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
        WINDOWS: "153e86df76d96731db8ec34e0c5c2b06fc2b8d82ae40bb5ec2c1e098e1a79e89",
        FILE: "60fee6ceffa8880ba5dcfec37be5a577740793afee4c86c3a4a3a91df0a4c4a3",
        META: "57a3a63ef924e1f10bc83e673213841be4885f5ad52f0e606775a4fc030bc0d4",
    }
    for path, digest in pins.items():
        require(sha(path) == digest, f"source digest mismatch {path}")
    fit = rows(FIT)
    panel = read(PANEL)
    pool = set(read(POOL)["ids"])
    dev = rows(DEV)
    ids = [r["id"] for r in fit]
    users = {key.split("|")[0] for key in ids}
    require(ids == panel["fit"] and len(ids) == len(users) == 128, "panel mismatch")
    require(len(pool) == 420 and set(ids) <= pool, "training pool mismatch")
    require(len(dev) == 140 and set(panel["dev"]) == {r["id"] for r in dev}, "dev mismatch")
    require(not users.intersection(r["id"].split("|")[0] for r in dev), "dev user overlap")
    require(not set(map(qid, fit)).intersection(map(qid, dev)), "dev question overlap")
    logs = {r["sample_id"]: r for r in rows(WINDOWS)}
    require(set(logs) == pool, "raw prompt IDs differ from pool")
    sequences = by_user(users)
    bank = read(META)
    output = []
    for i, (row, src, expert) in enumerate(zip(fit, rows(SOURCE), rows(EXPERT), strict=True), 1):
        sid = row["id"]
        require(sid == src["id"] == expert["id"], "author ID mismatch")
        require(row["content"] == (src["text"] if src["used"] else expert["content"]),
                "source draft mismatch")
        current, previous = unpack(logs[sid])
        require(len(previous) == 199, "wrong history length")
        source = "DK" if src["used"] else "expert"
        output.append(extract(i, row, source, current, previous, sequences[sid.split("|")[0]], bank))
    return output
