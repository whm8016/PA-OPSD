"""Generate and verify one candidate using the upstream reflection prompt."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


def literal(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)
    raise ValueError(name)


def diagnostic_prompt(row, skill=""):
    return (
        row["problem"]
        + ("\nDiagnostic experience:\n" + skill if skill else "")
        + "\n"
        + row["action_space"]
    )


def verify_prompt(record, row, skill=""):
    if (
        record["prompt_sha256"]
        != hashlib.sha256(diagnostic_prompt(row, skill).encode()).hexdigest()
    ):
        raise ValueError("Prediction belongs to a different history or prompt")


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("input", "upstream", "model", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument(
        "--case-from",
        type=Path,
        help="Run the raw source-case control for a previous reflection",
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    manifest = json.loads((a.input / "manifest.json").read_bytes())
    if manifest.get("history_protocol") != "official_full_history_v1":
        raise ValueError("Prepare complete official histories first")
    for name in ("admission.jsonl", "source.jsonl"):
        if (
            hashlib.sha256((a.input / name).read_bytes()).hexdigest()
            != manifest["files"][name]
        ):
            raise ValueError("Full-history inputs changed")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda"},
        local_files_only=True,
    ).eval()

    def generate(prompt, limit):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(
            model.device
        )
        if ids.shape[1] + limit > model.config.max_position_embeddings:
            raise ValueError(
                f"Full prompt ({ids.shape[1]}) plus {limit} exceeds model context"
            )
        with torch.inference_mode():
            out = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=limit,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)

    def log(name, record):
        with (a.out / (name + ".jsonl")).open("a", encoding="utf-8") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)

    def rows(name):
        return [
            json.loads(s)
            for s in (a.input / (name + ".jsonl"))
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def diagnose(row, skill=""):
        prompt = diagnostic_prompt(row, skill)
        raw = generate(prompt, 64)
        try:
            value = json.loads(raw)
            pred = value.get("diagnosis") if isinstance(value, dict) else None
            if pred not in (
                "Recall Failure",
                "Conceptual Gap",
                "Procedural Error",
                "Transfer Deficit",
            ):
                pred = None
        except ValueError:
            pred = None
        gold = json.loads(row["solution"])["diagnosis"]
        return {
            "id": row["task_id"],
            "gold": gold,
            "prediction": pred,
            "raw": raw,
            "ok": pred == gold,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        }

    if a.case_from:
        reflection = json.loads(
            (a.case_from / "reflection.jsonl").read_text(encoding="utf-8")
        )
        origin = next(r for r in rows("source") if r["task_id"] == reflection["id"])
        old = next(
            r
            for r in map(
                json.loads,
                (a.case_from / "source.jsonl").read_text(encoding="utf-8").splitlines(),
            )
            if r["id"] == origin["task_id"]
        )
        verify_prompt(old, origin)
        if origin["problem"] not in reflection["prompt"]:
            raise ValueError("Reflection belongs to a different history")
        case = (
            origin["problem"]
            + "\nPrior diagnosis: "
            + old["raw"]
            + "\nTraining reference: "
            + origin["solution"]
        )
        (a.out / "case.txt").write_text(case, encoding="utf-8")
        for row in rows("admission"):
            log("cases", diagnose(row, case))
        return
    source = []
    for row in rows("source"):
        record = diagnose(row)
        log("source", record)
        source.append((row, record))
    row, record = next(((r, v) for r, v in source if not v["ok"]), source[0])
    template = literal(
        a.upstream / "opd_evolver/pipelines/memory_prompts.py", "REFLECTION_PROMPT"
    )
    prompt = template.format(
        task_description=row["problem"] + "\n" + row["action_space"],
        outcome="success" if record["ok"] else "failure",
        total_reward=int(record["ok"]),
        execution_trace=record["raw"]
        + "\nTraining reference diagnosis: "
        + record["gold"],
    )
    raw = generate(prompt, 768)
    log("reflection", {"id": row["task_id"], "prompt": prompt, "raw": raw})
    cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
    value = json.loads(cleaned)
    tips = value.get("new_tips") or []
    tip = next(
        (
            t
            for t in tips
            if isinstance(t, dict)
            and isinstance(t.get("content"), str)
            and t["content"].strip()
        ),
        None,
    )
    if tip is None:
        (a.out / "result.json").write_text(
            json.dumps({"accepted": False, "reason": "no tip"}), encoding="utf-8"
        )
        return
    skill = str(tip.get("trigger", "")) + " " + tip["content"]
    (a.out / "candidate.txt").write_text(skill, encoding="utf-8")
    pairs = []
    for row in rows("admission"):
        baseline, aided = diagnose(row), diagnose(row, skill)
        log("admission", {"baseline": baseline, "aided": aided})
        pairs.append((baseline, aided))
    score(a.input, a.out, pairs, skill)


def score(source, out, pairs, skill):
    labels = [
        "Recall Failure",
        "Conceptual Gap",
        "Procedural Error",
        "Transfer Deficit",
    ]
    cfg = json.loads((source / "manifest.json").read_bytes())
    raw = (source / "admission.jsonl").read_bytes()
    if (
        cfg.get("history_protocol") != "official_full_history_v1"
        or hashlib.sha256(raw).hexdigest() != cfg["files"]["admission.jsonl"]
    ):
        raise ValueError("Score requires the frozen full-history admission file")
    inputs = {r["task_id"]: r for r in map(json.loads, raw.splitlines())}
    manifest = cfg["pools"]["admission"]
    if len(pairs) != len(manifest) or len({r["id"] for r in manifest}) != len(manifest):
        raise ValueError("Incomplete or duplicated admission panel")
    for (a, b), row in zip(pairs, manifest):
        verify_prompt(a, inputs[row["id"]])
        verify_prompt(b, inputs[row["id"]], skill)
        for record in (a, b):
            if record["id"] != row["id"] or record["gold"] != row["gold"]:
                raise ValueError("Mismatched pair")
            record["ok"] = record["prediction"] == row["gold"]
    scores, detail = [], []
    for arm in (0, 1):
        matrix = [[0] * 5 for _ in labels]
        for pair in pairs:
            record = pair[arm]
            pred = record["prediction"]
            matrix[labels.index(record["gold"])][
                labels.index(pred) if pred in labels else 4
            ] += 1
        counts = list(map(sum, matrix))
        denominators = [counts[i] + sum(row[i] for row in matrix) for i in range(4)]
        scores.append(
            sum(2 * matrix[i][i] / d if d else 0 for i, d in enumerate(denominators))
            / 4
        )
        detail.append(
            {
                "matrix": matrix,
                "counts": counts,
                "recall": [matrix[i][i] / n if n else 0 for i, n in enumerate(counts)],
            }
        )
    net = sum(int(b["ok"]) - int(a["ok"]) for a, b in pairs)
    target_repairs = sum(
        int(b["ok"]) - int(a["ok"]) for a, b in pairs if a["gold"] in labels[:2]
    )
    accepted = net > 0 and scores[1] > scores[0] and target_repairs > 0
    store = out / ("memory" if accepted else "shadow_memory")
    store.mkdir()
    (store / "tip_memory.json").write_text(
        json.dumps(
            [
                {
                    "id": "tip-1",
                    "content": skill,
                    "usage_count": len(pairs),
                    "success_count": sum(b["ok"] for _, b in pairs),
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for i, pair in enumerate(pairs):
        for selected, result in enumerate(pair):
            with (store / "usage_logs.jsonl").open("a", encoding="utf-8") as f:
                print(
                    json.dumps(
                        {
                            "task_id": f"{i}-{selected}",
                            "task_type": "diagnosis",
                            "status": "complete",
                            "retrieved_candidates": {"tip": ["tip-1"]},
                            "selected_memory_ids": {
                                "tip": ["tip-1"] if selected else []
                            },
                            "env_reward": int(result["ok"]),
                            "success": result["ok"],
                        }
                    ),
                    file=f,
                )
    (out / "result.json").write_text(
        json.dumps(
            {
                "net": net,
                "macro_f1": scores,
                "labels": labels,
                "details": detail,
                "source": str(source),
                "input_manifest_sha256": hashlib.sha256(
                    (source / "manifest.json").read_bytes()
                ).hexdigest(),
                "skill_sha256": hashlib.sha256(skill.encode()).hexdigest(),
                "aggregate_gate": net > 0 and scores[1] > scores[0],
                "target_net": target_repairs,
                "accepted": accepted,
                "denominator": len(pairs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
