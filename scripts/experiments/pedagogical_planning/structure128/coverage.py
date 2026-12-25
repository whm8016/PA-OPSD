"""Describe support, never infer correctness from an empty channel."""

from collections import Counter
import shutil, sys
from ..qwen_md.prepare import STATE
from .build import ROOT, LAST, LABELS, load, rows, save, sha


def run(out):
    ids = load(ROOT / "data02/panel.json")
    m = {r["id"]: r for r in rows(LAST / "local_only.jsonl")}
    states = {r["sample_id"]: r for r in rows(STATE / "states.jsonl")}
    assert (
        sha(STATE / "states.jsonl")
        == load(STATE / "manifest.json")["sha256"]["states.jsonl"]
    )
    details = {}
    for key in ["fit", "dev"]:
        for y in LABELS:
            group = [k for k in ids[key] if m[k]["diagnosis"] == y]
            fields = {}
            for name in [
                "same_question",
                "same_cluster",
                "full_path",
                "subject_path",
                "operation",
                "transfer",
                "strict_transfer",
                "different_condition",
                "different_role",
            ]:
                channels = [states[k]["channels"][name] for k in group]
                fields[name] = dict(
                    n=sum(bool(x["n_events"]) for x in channels),
                    successful=sum(x["n_correct"] > 0 for x in channels),
                    missing=Counter(
                        str(x.get("missing_reason"))
                        for x in channels
                        if not x["n_events"]
                    ),
                )
            evidence = [m[k]["valid"] for k in group] if key == "fit" else None
            details[key + " " + y] = dict(
                n=len(group),
                channels=fields,
                reviewed_success=sum(
                    any(w.endswith(" 对") for w in v) for v in evidence
                )
                if evidence
                else None,
            )
            print(
                key,
                y,
                len(group),
                fields["strict_transfer"],
                fields["different_condition"],
                fields["full_path"]["successful"],
            )
    save(out / "details.json", details)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    run(out)
