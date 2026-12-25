"""Reusable evidence-based correction. No cohort, reference set or model credentials."""
from datetime import datetime
from . import critic, guard, rewrite


def validate(row):
    """A raw-data adapter must authenticate the card and attempts before this check."""
    for name in ("qid", "question", "strategy", "demo", "notes"):
        if not isinstance(row[name], str) or not row[name].strip():
            raise ValueError(f"empty {name}")
    cutoff = datetime.fromisoformat(row["time"])
    seen = set()
    for record in row["history"]:
        stamp = datetime.fromisoformat(record["time"])
        key = record["id"], stamp
        if stamp >= cutoff or record["id"] == row["qid"] or key in seen:
            raise ValueError("ineligible history")
        if not isinstance(record["id"], str) or not record["id"].isdigit():
            raise ValueError("invalid history question ID")
        if not record["question"].strip() or type(record["correct"]) not in (bool, type(None)):
            raise ValueError("invalid history evidence")
        seen.add(key)


def assess(row, before, pair, after):
    """Check the candidate, including any new errors in previously clean material."""
    problems = guard.flags(row, pair)
    decisions = {}
    for role in critic.ROLES:
        old = critic.precision(before[role])
        new = critic.precision(after[role])
        unresolved = [a for a in after[role] if a[2] != "+"]
        decisions[role] = {
            "before": old, "after": new, "unresolved": unresolved, "flags": problems[role],
            "clean": not unresolved and not problems[role],
            "improved": new > old,
        }
    return decisions


def correct(row, complete):
    """Use a caller-supplied logged chat transport returning complete JSON text.

    Generates a candidate, never a training record. Each call is a fresh conversation.
    Evaluation references, adjudications and previous corrected packs are unnecessary.
    """
    validate(row)
    before = critic.read_graph(row, complete(critic.critique(row, row)))
    pair = rewrite.parse(row, complete(rewrite.prepare(row, before)))
    after = critic.read_graph(row, complete(critic.critique(row, pair)))
    checks = assess(row, before, pair, after)
    return {"original": before, "candidate": pair, "verify": after, "checks": checks,
            "eligible_for_review": all(item["clean"] for item in checks.values())}
