"""Freeze one four-way LongTutor rubric prompt for every development case."""

import argparse
from pathlib import Path

from scripts.experiments.opd_evolver import conditional_memory as mem
from scripts.experiments.opd_evolver import conditional_packet

RUBRIC = (
    "按 LongTutor 标注准则依次判断。相关历史正确率高于80%且距上次相关答对超过4个整天，考虑回忆失败。"
    "低于50%或相关记录为零，考虑概念缺口。高于50%且间隔小于4个整天时，比较当前题与历史题实际要求："
    "同一知识要用到新情境或新表述，考虑迁移不足；熟悉情境下的多步计算或组合操作，考虑步骤错误。"
    "处在阈值边界、缺少正确先例或线索冲突时，回看原题面与历史再判断。没有作答过程时不要编造首次出错步骤。"
    "保持原任务与输出格式。"
)


def history_summary(records, now):
    correct = [(pos, h) for pos, h in records if h["result"] == "正确"]
    if not records:
        return "相关记录0条，正确率和上次答对间隔均无定义。"
    ratio = round(len(correct) / len(records), 2)
    text = f"相关答对{len(correct)}/{len(records)}，正确率{ratio:.0%}。"
    if correct:
        pos, h = max(correct, key=lambda rec: (rec[1]["date"], rec[0]))
        gap = (now - h["date"]).days
        text += f"最近相关答对为第{pos}条[{h['qid']}]，相隔{gap}个整天。"
    else:
        text += "未找到相关答对记录。"
    return text


def advice(row):
    current = mem.fields(row["question_info"])
    now = current["date"]
    tags = set(current["concepts"])
    history = row["history_info"]
    if len(history) != 199 or now is None:
        raise ValueError("Expected a dated current item and the official prefix")
    related = []
    for pos, raw in enumerate(history, 1):
        h = mem.fields(raw)
        if h["date"] is None or h["date"] > now or h["result"] not in {"正确", "错误"}:
            raise ValueError("Invalid official prefix")
        if tags.intersection(h["concepts"]):
            related.append((pos, h))
    text = "公开序列前199条中，与本题至少共享一个完整知识点的统计：" + history_summary(
        related, now
    )
    earlier = [(pos, h) for pos, h in related if h["date"] < now]
    if len(earlier) < len(related):
        text += (
            f"其中{len(related) - len(earlier)}条与当前题同一开始时刻，完成先后未知。"
            "只算严格更早作答时：" + history_summary(earlier, now)
        )
    return text + RUBRIC


def prepare(out, tokenizer):
    out.mkdir(exist_ok=False, parents=True)
    manifest, rows = mem.packet(
        mem.DEV, "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
    )
    decisions = [
        {"id": k, "active": True, "text": advice(rows[k])} for k in manifest["ids"]
    ]
    mem.ar.write_rows(out / "decisions_before_answers.jsonl", decisions)
    old = mem.ROOT / "time_evidence_20261211_r2"
    bound = mem.ar.read_json(old / "packet/binding.json")
    controls = list(mem.ar.rows(mem.checked(old / "card140.jsonl", bound["control"])))
    if [r["id"] for r in controls] != manifest["ids"] or len(decisions) != 140:
        raise ValueError("Unmatched controls")
    mem.ar.write_rows(out / "card140.jsonl", (dict(r, active=True) for r in controls))
    conditional_packet.prepare(out, tokenizer, out / "packet", experience_for=advice)
    binding_file = out / "packet/binding.json"
    binding = mem.ar.read_json(binding_file)
    binding.update(
        rule=RUBRIC,
        success="100/140 minimum, 120/140 target; frozen model responses only; exploratory development",
    )
    mem.ar.write_json(binding_file, binding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    prepare(args.out, args.tokenizer)
