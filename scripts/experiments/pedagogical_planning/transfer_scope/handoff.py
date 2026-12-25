"""Local train-only challenge bank. Never serve this file to a deployed model."""

import itertools
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ..event_readout.run import release
from .common import LABELS, go, lines, new, read, sha, write


def run(out, folder):
    p = Path(folder)
    a = p / "data01"
    d = p / "d02"
    relations = {(r["current"], r["old"]): r for r in read(new / "pairs.jsonl")}
    items = {r["q"]: r for r in read(new / "items.jsonl")}
    clusters = {r["question_id"]: r["cluster"] for r in read(release / "items.jsonl")}
    public = []
    teacher = []
    byitem = defaultdict(list)

    def first(f):
        return itertools.islice(read(f), 420)

    for s, target, v, sel, h, fold in zip(
        first(a / "samples.jsonl"),
        read(a / "supervision.jsonl"),
        read(d / "oof.jsonl"),
        read(new / "train420.jsonl"),
        first(a / "public.jsonl"),
        first(d / "samples.jsonl"),
        strict=True,
    ):
        assert (
            s["id"]
            == target["id"]
            == v["id"]
            == sel["sample_id"]
            == h["id"]
            == fold["id"]
        )
        assert s["split"] == "sft" and s["qid"] == sel["current"] == fold["qid"]
        q = s["qid"]
        last = h["hist"][-1]
        cut = datetime.fromisoformat(last["time"])
        assert cut == datetime.fromisoformat(sel["cutoff"])
        earlier = [
            (j + 1, r)
            for j, r in enumerate(h["hist"][:-1])
            if datetime.fromisoformat(r["time"]) < cut
        ]
        assert len(earlier) == s["n"]
        pred = v["diagnosis"]["strict_with_table"]
        ref = target["d"]
        public.append(
            {
                "id": s["id"],
                "qid": q,
                "fold": fold["fold"],
                "cluster": s["cluster"],
                "cutoff": sel["cutoff"],
                "prefix_len": len(earlier),
                "oof": LABELS[pred],
            }
        )
        pick = sel["selected"]
        evidence = None
        if pick:
            rel = relations[q, pick]
            assert (
                rel["kind"] in ("同构", "变式")
                and pick != q
                and pick in sel["eligible"]
            )
            ok = [(j, r) for j, r in earlier if r["q"] == pick]
            assert ok and all(r["ok"] for _, r in ok)
            j, r = ok[-1]
            assert not items[q]["blocked"] and not items[pick]["blocked"]
            evidence = {
                "old": pick,
                "position": j,
                "time": r["time"],
                "kind": rel["kind"],
                "shared": rel["shared"],
                "delta": rel["delta"],
                "image": bool(items[q]["images"] or items[pick]["images"]),
            }
        teacher.append(
            {
                "id": s["id"],
                "label": LABELS[ref],
                "oof_error": pred != ref,
                "prior": LABELS[pred],
                "source_fold": fold["fold"],
                "contrast": evidence,
            }
        )
        byitem[q].append(len(public) - 1)
    assert len(teacher) == 420
    lines(out / "oof_index.jsonl", public)
    lines(out / "train_only.jsonl", teacher)
    pairs = []
    for q, group in byitem.items():
        for i, j in itertools.combinations(group, 2):
            a1, b1 = teacher[i], teacher[j]
            if {a1["label"], b1["label"]} != set(LABELS[2:]):
                continue
            assert a1["source_fold"] == b1["source_fold"]
            pairs.append(
                {
                    "qid": q,
                    "fold": a1["source_fold"],
                    "a": a1["id"],
                    "b": b1["id"],
                    "both": all(x["contrast"] for x in (a1, b1)),
                    "either": any(x["contrast"] for x in (a1, b1)),
                }
            )
    lines(out / "same_question.jsonl", pairs)
    cut = []
    for fold in range(5):
        dst = [j for j, r in enumerate(public) if r["fold"] == fold]
        forbidden = {public[j]["qid"] for j in dst}
        deny = {public[j]["cluster"] for j in dst}
        origin = [
            j
            for j, r in enumerate(public)
            if r["fold"] != fold
            and r["cluster"] not in deny
            and (
                not teacher[j]["contrast"]
                or (
                    teacher[j]["contrast"]["old"] not in forbidden
                    and clusters[teacher[j]["contrast"]["old"]] not in deny
                )
            )
        ]
        assert not set(origin) & set(dst)
        cut.append(
            {
                "fold": fold,
                "source_ids": [public[j]["id"] for j in origin],
                "validation_ids": [public[j]["id"] for j in dst],
            }
        )
    lines(out / "folds.jsonl", cut)
    summary = {
        "rows": len(teacher),
        "errors": sum(r["oof_error"] for r in teacher),
        "selected": sum(bool(r["contrast"]) for r in teacher),
        "paired": len(pairs),
        "items": len({r["qid"] for r in pairs}),
        "both": sum(r["both"] for r in pairs),
        "either": sum(r["either"] for r in pairs),
        "transfer_errors": Counter(
            r["prior"] for r in teacher if r["label"] == LABELS[3]
        ),
        "transfer_evidence": Counter(
            (r["contrast"] or {}).get("kind", "none")
            for r in teacher
            if r["label"] == LABELS[3]
        ),
        "source": sha(new / "train420.jsonl"),
        "api": 0,
        "teacher_forward": 0,
        "updates": 0,
    }
    write(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    go(run)
