"""Freeze timestamp-aware recall advice and its deterministic comparator."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.experiments.opd_evolver import conditional_memory as mem
from scripts.experiments.opd_evolver import conditional_packet, recall_exception

OLD = mem.ROOT / "conditional_memory_20261211_r3"


def decision(row):
    facts = mem.evidence(row)
    active = recall_exception.fires(facts, recall_exception.GATE)
    now = mem.fields(row["question_info"])["date"]
    times = [mem.fields(h)["date"] for h in row["history_info"]]
    if len(times) != 199 or any(t is None or t > now for t in times):
        raise ValueError("Invalid official history")
    ties = sum(t == now for t in times)
    text = None
    if active:
        f = facts["shared"]
        last = f["last_right"]
        text = (
            f"在时间严格早于本题的共享知识点记录中，答对 {f['right']}/{f['n']} 次。"
            f"最近一次答对是历史第 {last['position']} 条［{last['qid']}］，距本题约 {last['days']:.1f} 天。"
        )
        if ties:
            text += (
                f"另有 {ties} 条记录与本题的开始时间相同，先后顺序无法核实。"
                "这个间隔只描述能排定先后的那部分历史，不能据此断定中间一直没有练习。"
                "只用严格在先的记录核对学生是否做过当前题所需的操作，再判断错因。"
            )
        else:
            text += (
                "给出的199条历史全部早于本题。先核对所引题与本题所需操作；"
                "如果先前能完成相同操作，且较长时间未再答对相关题，考虑回忆失败。"
                "如果只有宽泛知识点相同，单凭时间间隔仍不足以判定错因。"
            )
    return {
        "active": active,
        "ties": ties,
        "reliable": active and ties == 0,
        "text": text,
    }


def run(out, tokenizer):
    out.mkdir(exist_ok=False, parents=True)
    m, rows = mem.packet(
        mem.DEV, "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
    )
    decisions = {k: decision(rows[k]) for k in m["ids"]}
    mem.ar.write_rows(
        out / "decisions_before_answers.jsonl",
        (dict(v, id=k) for k, v in decisions.items()),
    )
    # Source digest is independently pinned by the old portable GPU packet.
    old_binding = mem.ar.read_json(
        mem.checked(
            OLD / "packet/binding.json",
            "d2d6ff3446d1ba0ce4f29f97158f02a0424ea38e9eb1b4fb59bffa71c8058074",
        )
    )
    control = mem.ar.index(
        mem.ar.rows(mem.checked(OLD / "card140.jsonl", old_binding["control"])), "id"
    )
    if set(control) != set(decisions):
        raise ValueError("Card baseline mismatch")
    full = []
    for k, d in decisions.items():
        r = control[k]
        full.append(
            dict(
                r,
                active=d["active"],
                old_hard=mem.RECALL if d["active"] else r["always"],
                hard_prediction=mem.RECALL if d["reliable"] else r["always"],
            )
        )
    mem.ar.write_rows(out / "card140.jsonl", full)
    conditional_packet.prepare(
        out, tokenizer, out / "packet", experience_for=lambda row: decision(row)["text"]
    )
    # Preparing the controls already imported the other pinned upstream tree.
    subprocess.run(
        [
            sys.executable,
            "-c",
            ("import sys; from pathlib import Path; "
            "from scripts.experiments.opd_evolver import conditional_packet as c; "
            "p=Path(sys.argv[1]); c.verify_rendered(p,c.verify(p)[1])"),
            str(out / "packet"),
        ],
        check=True,
    )
    stages = []
    for r in mem.ar.rows(
        mem.checked(
            recall_exception.STAGE,
            "a25f48e61e7eccdf0f8222943b8bd4c3703fd71442a31bfcfefcc88793415c10",
        )
    ):
        _, row = recall_exception.stage_public(r)
        stages.append(dict(id=r["sample_id"], **decision(row)))
    mem.ar.write_rows(out / "stage_before_labels.jsonl", stages)
    gold = {
        r["sample_id"]: json.loads(r["messages"][2]["content"])["diagnosis"]
        for r in mem.ar.rows(recall_exception.STAGE)
    }
    stage_groups = {}
    for name, condition in (("complete", True), ("ambiguous", False)):
        stage_groups[name] = dict(
            Counter(
                gold[r["id"]]
                for r in stages
                if r["active"] and r["reliable"] == condition
            )
        )
    baseline = {
        name: sum(r[name] == r["gold"] for r in full)
        for name in ("always", "old_hard", "hard_prediction")
    }
    counts = [r["tokens"] for r in mem.ar.rows(out / "packet/audit.jsonl")]
    mem.ar.write_json(
        out / "summary.json",
        {
            "stage_groups": stage_groups,
            "official_dev_offline": baseline,
            "active": len(counts),
            "reliable": sum(d["reliable"] for d in decisions.values()),
            "input_tokens": sum(counts),
            "longest": max(counts),
            "new_gpu_answers": 0,
            "judge_calls": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    run(args.out, args.tokenizer)
