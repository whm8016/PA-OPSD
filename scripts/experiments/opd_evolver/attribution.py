"""Freeze and test contrastive diagnostic rules without updating weights."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from threading import Lock

from .prepare import (
    ACTION,
    BUNDLE,
    HISTORY_PROTOCOL,
    LABELS,
    full_problems,
    projected,
    timestamp,
)

ROOT = Path("outputs/pa_opsd")
INVENTORY = ROOT / "skill_induction_20261203_offline_r1/source_inventory.jsonl"
BASE = ROOT / "opdevolver_20261208_r1/verified_base.json"
TARGET, CONTROL = LABELS[0], LABELS[2]
PREFIX_ARCHIVE = (
    ROOT
    / "official_diagnosis_420/class_weighted_15811_r2/runs/old_train_scores/fixed_prefix.jsonl"
)
PREFIX_SHA256 = "b5c9e25edc86af85d1beece0d944f66104c95c40295aedf99620f61b5346c9f5"
WRITERS = ("qwen", "bupt")
DEFINITIONS = (
    "LongTutor diagnosis definitions:\n"
    "Recall Failure: Forgot previously mastered knowledge (> 4 days).\n"
    "Procedural Error: Understands concept but fails in calculation/steps "
    "(Complex problem or careless mistake)."
)
INSTRUCTION = """比较诊断记录中两种容易混淆的错因：Recall Failure 与 Procedural Error。
根据可见的严格在先历史，提出一条可在新学生身上检查的判别条件，写清何时不能用。
禁止推测学生的解题步骤；历史题太远或不涉及同种技能时，可回答证据不足。
只返回 JSON。证据不足时返回 {"status":"insufficient"}。
有规则时返回 {"status":"rule","rule":"通用判别条件和例外，最多180字，不含编号",
"citations":[{"case":"E1","qid":"历史题号","result":"正确或错误","skill":"该历史题知识点列表里的一个原始名称"}]}。
引用至少一条误诊案例与一条命中案例的在先历史。参考诊断仅供对照。"""


def read_rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def keys(row):
    return {(key, str(row[key])) for key in ("uid", "qid", "stem")}


def source_records(source):
    if source == "legacy":
        records = read_rows(INVENTORY)
        return records, {
            "kind": source,
            "rows": len(records),
            "path": INVENTORY.as_posix(),
        }
    if source != "prefix420":
        raise ValueError("Unknown induction source")
    data = PREFIX_ARCHIVE.read_bytes()
    if sha256(data).hexdigest() != PREFIX_SHA256:
        raise ValueError("Unexpected fixed-prefix prediction archive")
    records = []
    for line in data.splitlines():
        item = json.loads(line)
        scores = item["base_scores"]
        if set(scores) != set(LABELS) or item["base"] != max(scores, key=scores.get):
            raise ValueError("Frozen base prediction disagrees with candidate scores")
        records.append(
            {
                "sample_id": item["_key"],
                "gold": item["gold"],
                "prediction": item["base"],
                "json_status": "blank_prefix"
                if item["blank_prefix"]
                else "complete_prefix",
            }
        )
    return records, {
        "kind": source,
        "rows": len(records),
        "path": PREFIX_ARCHIVE.as_posix(),
        "sha256": PREFIX_SHA256,
        "prediction_column": "base",
    }


def freeze(source="prefix420"):
    problems = full_problems()
    train = {row["id"]: row for row in read_rows(BUNDLE / "train.jsonl")}
    dev = read_rows(BUNDLE / "dev.jsonl")
    locked = set().union(*(keys(row) for row in dev))
    records, provenance = source_records(source)
    if len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("Repeated rollout IDs require explicit aggregation")
    groups = {TARGET: [], CONTROL: []}
    for item in records:
        row = train[item["sample_id"]]
        if row["gold"] != item["gold"]:
            raise ValueError("Reference mismatch")
        if (
            item["json_status"] in ("valid_native_json", "complete_prefix")
            and item["prediction"] == CONTROL
            and row["gold"] in groups
            and not row["image"]
            and not keys(row) & locked
        ):
            groups[row["gold"]].append(row)
    counts = {
        label: {"rows": len(rows), "stems": len({r["stem"] for r in rows})}
        for label, rows in groups.items()
    }
    sources = []
    limit = 4 if source == "legacy" else len(groups[TARGET])
    for label, prefix in ((TARGET, "E"), (CONTROL, "C")):
        chosen = []
        for row in sorted(
            groups[label], key=lambda r: sha256(("42|" + r["id"]).encode()).digest()
        ):
            if keys(row) & locked:
                continue
            locked.update(keys(row))
            chosen.append(row)
            sources.append(
                {
                    "case": prefix + str(len(chosen)),
                    "id": row["id"],
                    "problem": projected(row, problems)["problem"],
                    "gold": label,
                    "prediction": CONTROL,
                }
            )
            if len(chosen) == limit:
                break
        if len(chosen) < 4 or (label == CONTROL and len(chosen) != limit):
            raise ValueError("Insufficient distinct cases for balanced comparison")
        limit = len(chosen)
    panel = [
        {"id": r["id"], "gold": r["gold"], "problem": projected(r, problems)["problem"]}
        for r in dev
        if not r["image"]
    ]
    return {
        "seed": 42,
        "history_protocol": HISTORY_PROTOCOL,
        "counts": counts,
        "inventory": dict(Counter(r["json_status"] for r in records)),
        "base_hashes": json.loads(BASE.read_text()),
        "instruction": INSTRUCTION,
        "citation_schema": "fields",
        "sources": sources,
        "panel": panel,
        "source_archive": provenance,
        "sizes": sorted({1, 4, limit}),
        "primary_arm": f"bupt_{limit}",
        "use_evidence_cards": source == "prefix420",
        "invalid_retries": 1 if source == "prefix420" else 0,
        "writers": WRITERS,
        "induction_budget": 3072 if source == "prefix420" else 4096,
        "diagnosis_budget": 64,
        "screening": (
            "Only the largest BUPT arm is primary; require a direct Recall-as-Procedural repair. "
            if source == "prefix420"
            else ""
        )
        + "Proceed only to independent confirmation if target net > 0, "
        "procedural net >= 0 and macro-F1 improves. No automatic training.",
    }


def subset(plan, size):
    return [r for r in plan["sources"] if int(r["case"][1:]) <= size]


def citation_matches(block, citation, schema, current):
    if "时间: " in current and timestamp(block) >= timestamp(current):
        return False
    if schema == "quote":
        quote = citation["quote"].strip()
        return len(quote) >= 4 and quote in block
    skills = re.search(r"^知识点: (.+)$", block, re.MULTILINE)
    outcome = re.search(r"^结果: (正确|错误)$", block, re.MULTILINE)
    return bool(
        skills
        and outcome
        and outcome[1] == citation["result"]
        and citation["skill"] in [s.strip() for s in re.split("[,，]", skills[1])]
    )


def checked(raw, cases, schema="fields"):
    """Verify that each citation belongs to the claimed historical question."""
    value = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
    if value == {"status": "insufficient"}:
        return None
    rule = value["rule"]
    if (
        value["status"] != "rule"
        or not isinstance(rule, str)
        or not 1 <= len(rule.strip()) <= 180
    ):
        raise ValueError("Invalid rule")
    contexts = {r["case"]: r["problem"].split("\n当前题\n") for r in cases}
    cited = set()
    for citation in value["citations"]:
        case = citation["case"]
        history, current = contexts[case]
        blocks = re.findall(
            r"^\[(\d+)\]\n(.*?)(?=^\[\d+\]\n|\Z)", history, re.MULTILINE | re.DOTALL
        )
        matching = [block for qid, block in blocks if qid == str(citation["qid"])]
        if not matching:
            raise KeyError(citation["qid"])
        if not any(
            citation_matches(block, citation, schema, current) for block in matching
        ):
            raise ValueError("Historical citation does not match the record")
        cited.add(case[0])
    if cited != {r["case"][0] for r in cases} or re.search(
        r"\[\d+\]|\b[ECRH]\d+\b", rule, flags=re.ASCII
    ):
        raise ValueError("Both kinds of evidence and a reusable rule required")
    return rule.strip()


def generator(writer, path, plan, out):
    if writer == "bupt":
        from openai import OpenAI

        from scripts.experiments.longtutor_reeval.judge_provider import (
            PROVIDERS,
            log_judge_calls,
        )

        provider = PROVIDERS["bupt"]
        client = OpenAI(
            base_url=provider.url, api_key=provider.key(), max_retries=0, timeout=240
        )
        log_judge_calls(client, out / "usage.jsonl")
        save(
            out / "backend.json",
            {"model": provider.model, "endpoint": provider.url, "temperature": 0},
        )

        log_lock = Lock()

        def complete(prompt, limit):
            res = client.chat.completions.create(
                model=provider.model,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=limit,
                extra_body={"thinking": {"type": "disabled"}},
                **(
                    {"response_format": {"type": "json_object"}}
                    if plan.get("case_notes")
                    else {}
                ),
            )
            with (
                log_lock,
                (out / "responses.jsonl").open("a", encoding="utf8") as stream,
            ):
                print(
                    json.dumps(
                        {
                            "response_id": res.id,
                            "finish": res.choices[0].finish_reason,
                            "budget": limit,
                            "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                        }
                    ),
                    file=stream,
                )
            return res.choices[0].message.content or ""

        return complete

    import hashlib

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if path is None:
        raise ValueError("--model-path must point to the pinned Qwen checkpoint")
    for name, expected in plan["base_hashes"].items():
        with (path / name).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Unexpected Qwen file: " + name)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    ).eval()
    save(
        out / "backend.json",
        {"model": str(path), "greedy": True, "base_hashes": plan["base_hashes"]},
    )

    def complete(prompt, limit):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(
            model.device
        )
        if ids.shape[1] + limit > model.config.max_position_embeddings:
            raise ValueError(
                f"Full prompt ({ids.shape[1]}) plus {limit} exceeds model context"
            )
        with torch.inference_mode():
            result = model.generate(ids, do_sample=False, max_new_tokens=limit)
        return tok.decode(result[0, ids.shape[1] :], skip_special_tokens=True)

    return complete


def evidence_card(row):
    """One verifiable pointer for revisiting the last full case of each kind."""
    history, current = row["problem"].split("\n当前题\n")
    current_skill = re.search(r"^知识点: (.+)$", current, re.MULTILINE)[1]
    skill = re.split("[,，]", current_skill)[-1].strip()
    candidates = []
    for qid, block in re.findall(
        r"^\[(\d+)\]\n(.*?)(?=^\[\d+\]\n|\Z)", history, re.MULTILINE | re.DOTALL
    ):
        days = (timestamp(current) - timestamp(block)).total_seconds() / 86400
        if days <= 0:
            continue
        tags = [
            s.strip()
            for s in re.split(
                "[,，]", re.search(r"^知识点: (.+)$", block, re.MULTILINE)[1]
            )
        ]
        result = re.search(r"^结果: (正确|错误)$", block, re.MULTILINE)[1]
        match = skill in tags
        priority = (match, -days)
        candidates.append(
            (
                priority,
                {
                    "case": row["case"],
                    "qid": qid,
                    "skill": skill if match else tags[-1],
                    "result": result,
                    "current_skill": skill,
                    "days": round(days, 3),
                },
            )
        )
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def induce(plan, complete, out):
    # Each checkpoint shares the exact earlier cases and writer responses.
    seen = []
    previous = '{"status":"insufficient"}'
    last_cards = {}
    use_cards = plan.get("use_evidence_cards", False)
    ordered = sorted(
        plan["sources"], key=lambda r: (int(r["case"][1:]), r["case"][0] != "E")
    )
    for index, row in enumerate(ordered, 1):
        seen.append(row)
        fields = {k: row[k] for k in ("case", "problem", "gold", "prediction")}
        prompt = (
            plan["instruction"] + "\n逐例归纳。保留或修订上一版规则与有依据的引证。"
            "首个案例只引用已读类别；读过正反两类后须同时引用两类。"
            "同时间戳的历史保留在输入中，但不得作为严格在先的证据。"
            "\n上一版："
            + previous
            + (
                "\n已读误诊与命中各自最近一例的历史摘录。仅供核查，知识点不同须说明证据局限："
                + json.dumps(list(last_cards.values()), ensure_ascii=False)
                if use_cards
                else ""
            )
            + "\n当前完整案例："
            + json.dumps(fields, ensure_ascii=False)
        )
        event = {"case": row["case"], "attempts": []}
        for _ in range(1 + plan.get("invalid_retries", 0)):
            raw = complete(prompt, plan["induction_budget"])
            event.update(prompt=prompt, raw=raw)
            try:
                event["rule"] = checked(raw, seen, plan["citation_schema"])
                event["status"] = "cited" if event["rule"] else "insufficient"
                previous = raw.strip()
                if use_cards and event["rule"]:
                    value = json.loads(
                        previous.removeprefix("```json").removesuffix("```").strip()
                    )
                    cites = {}
                    for entry in value["citations"]:
                        cites[entry["case"][0]] = {
                            k: entry[k] for k in ("case", "qid", "skill", "result")
                        }
                    previous = json.dumps(
                        {
                            "status": "rule",
                            "rule": event["rule"],
                            "citations": list(cites.values()),
                        },
                        ensure_ascii=False,
                    )
                break
            except (ValueError, KeyError, AttributeError, TypeError) as exc:
                event.update(rule=None, status="invalid")
                event["attempts"].append(
                    {"prompt": prompt, "raw": raw, "error": str(exc)}
                )
                prompt += "\n上次输出未通过格式或历史引证核验。请核对原文，证据不足可返回 insufficient JSON。"
        save(out / f"read_{row['case']}.json", event)
        if event["status"] == "invalid":
            for size in plan["sizes"]:
                if 2 * size >= index:
                    save(out / f"pairs_{size}.json", event)
            return
        if use_cards:
            card = evidence_card(row)
            if card:
                last_cards[row["case"][0]] = card
        if index in (2 * size for size in plan["sizes"]):
            save(out / f"pairs_{index // 2}.json", event)


def scope(gold, baseline):
    if baseline == CONTROL:
        if gold == TARGET:
            return "target_error"
        if gold == CONTROL:
            return "correct_procedural"
    return "other"


def scope_counts(gold, baseline, predicted):
    counts = {
        key: {"n": 0, "fixed": 0, "lost": 0}
        for key in ("target_error", "correct_procedural", "other")
    }
    for truth, old, new in zip(gold, baseline, predicted, strict=True):
        group = counts[scope(truth, old)]
        group["n"] += 1
        group["fixed"] += int(old != truth and new == truth)
        group["lost"] += int(old == truth and new != truth)
    return counts


def evaluate(plan, root, digest, complete, out, primary_only=False):
    rules = {"none": None}
    definitions = plan.get("diagnosis_definitions")
    if definitions:
        rules["definitions_only"] = None
    summary = {}
    for writer in ("bupt",) if primary_only else WRITERS:
        folder = root / writer
        status = json.loads((folder / "status.json").read_text(encoding="utf8"))
        if status != {"plan_sha256": digest, "stage": writer, "state": "complete"}:
            raise ValueError("Mismatched induction run")
        for size in [max(plan["sizes"])] if primary_only else plan["sizes"]:
            event = json.loads(
                (folder / f"pairs_{size}.json").read_text(encoding="utf8")
            )
            arm = f"{writer}_{size}"
            if event["status"] == "invalid":
                summary[arm] = {
                    "status": "invalid_induction",
                    "n_scored": 0,
                    "eligible_for_confirmation": False,
                }
                continue
            rules[arm] = checked(
                event.get("rule_json", event["raw"]),
                subset(plan, size),
                plan.get("citation_schema", "quote"),
            )
    baseline = []
    definition_outputs = []
    for arm, rule in rules.items():
        predicted = []
        for i, row in enumerate(plan["panel"]):
            has_definitions = bool(definitions and arm != "none")
            prompt = (
                row["problem"]
                + ("\n" + definitions if has_definitions else "")
                + ("\nDiagnostic experience:\n" + rule if rule else "")
                + "\n"
                + ACTION
            )
            reused = arm not in ("none", "definitions_only") and not rule
            if reused:
                raw, label = (definition_outputs if has_definitions else baseline)[i]
            else:
                raw = complete(prompt, plan["diagnosis_budget"])
                try:
                    label = json.loads(raw)["diagnosis"]
                except (ValueError, KeyError, TypeError):
                    label = None
                if label not in LABELS:
                    label = None
            predicted.append(label)
            with (out / "predictions.jsonl").open("a", encoding="utf8") as stream:
                print(
                    json.dumps(
                        {
                            "id": row["id"],
                            "arm": arm,
                            "gold": row["gold"],
                            "raw": raw,
                            "prompt": prompt,
                            "prediction": label,
                            "baseline_scope": scope(
                                row["gold"], label if arm == "none" else baseline[i][1]
                            ),
                            "reused": reused,
                        }
                    ),
                    file=stream,
                )
            if arm == "none":
                baseline.append((raw, label))
            elif arm == "definitions_only":
                definition_outputs.append((raw, label))
        gold = [r["gold"] for r in plan["panel"]]
        matrix = [
            [
                sum(g == truth and p == pred for g, p in zip(gold, predicted))
                for pred in (*LABELS, None)
            ]
            for truth in LABELS
        ]
        fixed = Counter()
        lost = Counter()
        for g, p, (_, old) in zip(gold, predicted, baseline):
            fixed[g] += int(p == g and old != g)
            lost[g] += int(p != g and old == g)
        f1s = []
        for i, row in enumerate(matrix):
            denom = sum(row) + sum(r[i] for r in matrix)
            f1s.append(2 * row[i] / denom if denom else 0)
        summary[arm] = {
            "n": len(gold),
            "fixed": fixed,
            "lost": lost,
            "labels": LABELS,
            "abstained": arm not in ("none", "definitions_only") and not rule,
            "matrix": matrix,
            "recall": [r[i] / sum(r) if sum(r) else None for i, r in enumerate(matrix)],
            "macro_f1": sum(f1s) / len(LABELS),
            "baseline_groups": scope_counts(gold, [p for _, p in baseline], predicted),
        }
        summary[arm]["eligible_for_confirmation"] = (
            (
                (
                    arm == plan.get("primary_arm")
                    and summary[arm]["baseline_groups"]["target_error"]["fixed"] > 0
                )
                or plan.get("source_archive", {}).get("kind") != "prefix420"
            )
            and fixed[TARGET] > lost[TARGET]
            and fixed[CONTROL] >= lost[CONTROL]
            and summary[arm]["macro_f1"] > summary["none"]["macro_f1"]
        )
        if has_definitions and arm != "definitions_only":
            comparison = summary["definitions_only"]
            summary[arm]["eligible_for_confirmation"] &= (
                summary[arm]["baseline_groups"]["target_error"]["fixed"]
                > comparison["baseline_groups"]["target_error"]["fixed"]
                and summary[arm]["macro_f1"] > comparison["macro_f1"]
                and fixed[CONTROL] - lost[CONTROL]
                >= comparison["fixed"][CONTROL] - comparison["lost"][CONTROL]
            )
    save(out / "comparison.json", summary)


def gpu_decision(plan, root, digest):
    for stage in ("evaluate-primary", "evaluate"):
        evaluation = root / stage / "status.json"
        if not evaluation.exists():
            continue
        done = json.loads(evaluation.read_bytes())
        if done.get("plan_sha256") != digest or done.get("stage") != stage:
            raise ValueError("Primary evaluation receipt differs from plan")
        return {
            "gpu_needed": done["state"] == "running",
            "reason": stage + "_" + done["state"],
        }
    folder = root / "bupt"
    receipt = folder / "status.json"
    if not receipt.exists():
        return {"gpu_needed": False, "reason": "awaiting_bupt_induction"}
    status = json.loads(receipt.read_bytes())
    if status.get("plan_sha256") != digest or status.get("stage") != "bupt":
        raise ValueError("BUPT receipt belongs to a different plan or stage")
    if status["state"] != "complete":
        return {"gpu_needed": False, "reason": "bupt_" + status["state"]}
    size = max(plan["sizes"])
    event = json.loads((folder / f"pairs_{size}.json").read_bytes())
    if plan.get("case_notes"):
        coverage = json.loads((folder / "coverage.json").read_bytes())
        if coverage["valid_cases"] != len(plan["sources"]) or coverage["failed_cases"]:
            return {"gpu_needed": False, "reason": "incomplete_case_observations"}
    if event["status"] == "invalid":
        return {"gpu_needed": False, "reason": "invalid_primary_induction"}
    rule = checked(
        event.get("rule_json", event["raw"]),
        subset(plan, size),
        plan["citation_schema"],
    )
    return {
        "gpu_needed": bool(rule),
        "reason": "paired_inference" if rule else "insufficient_evidence",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("freeze", *WRITERS, "gpu-check", "evaluate", "evaluate-primary"),
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument(
        "--case-notes",
        action="store_true",
        help="Freeze independent full-case reading and checkpoint synthesis",
    )
    parser.add_argument(
        "--reuse-from", type=Path, help="Prior run of this exact frozen notes plan"
    )
    parser.add_argument(
        "--source",
        choices=("prefix420", "legacy"),
        help="Freeze only. Defaults to pinned fixed-base training scores.",
    )
    parser.add_argument(
        "--induction-budget",
        type=int,
        help="Shared writer token limit, frozen for every condition",
    )
    parser.add_argument(
        "--with-definitions",
        action="store_true",
        help="Add official definitions and, for the expanded study, a definitions-only control",
    )
    a = parser.parse_args()
    root = a.root
    planfile = root / "plan.json"
    if a.stage == "freeze":
        if a.reuse_from:
            parser.error("--reuse-from applies only to a case-notes writer")
        plan = freeze(a.source or "prefix420")
        if a.case_notes:
            if a.induction_budget is not None:
                parser.error("Case-notes budgets are frozen per backend")
            plan["case_notes"] = {
                "bupt": [4096, 8192, 16384],
                "qwen": [3072, 3072],
                "workers": {"bupt": 4, "qwen": 1},
            }
            del plan["induction_budget"]
        if a.induction_budget is not None:
            if not 1 <= a.induction_budget <= 8192:
                parser.error("Induction budget must be between 1 and 8192 tokens")
            plan["induction_budget"] = a.induction_budget
        if a.with_definitions:
            plan["instruction"] += "\n" + DEFINITIONS
            if plan["source_archive"]["kind"] == "prefix420":
                plan["diagnosis_definitions"] = DEFINITIONS
        root.mkdir(parents=True, exist_ok=False)
        save(planfile, plan)
        return
    if a.source or a.with_definitions or a.case_notes or a.induction_budget is not None:
        parser.error("Writer settings are fixed at freeze time")
    data = planfile.read_bytes()
    plan = json.loads(data)
    if plan.get("history_protocol") != HISTORY_PROTOCOL:
        raise ValueError("Refreeze the experiment with complete official histories")
    digest = sha256(data).hexdigest()
    reuse = None
    if a.reuse_from:
        if a.stage not in WRITERS or not plan.get("case_notes"):
            parser.error("--reuse-from applies only to a case-notes writer")
        reuse = a.reuse_from / a.stage
        status = json.loads((reuse / "status.json").read_bytes())
        if (
            (a.reuse_from / "plan.json").read_bytes() != data
            or status.get("plan_sha256") != digest
            or status.get("stage") != a.stage
        ):
            parser.error("Prior run differs in frozen plan or writer")
    if a.stage == "gpu-check":
        print(json.dumps(gpu_decision(plan, root, digest)))
        return
    if a.stage == "evaluate-primary":
        decision = gpu_decision(plan, root, digest)
        if decision["reason"] != "paired_inference":
            parser.error("GPU stage deferred: " + decision["reason"])
    out = root / a.stage
    out.mkdir(exist_ok=False)
    status = {"plan_sha256": digest, "stage": a.stage, "state": "running"}
    save(out / "status.json", status)
    try:
        complete = generator(a.stage, a.model_path, plan, out)
        if a.stage in ("evaluate", "evaluate-primary"):
            evaluate(
                plan,
                root,
                digest,
                complete,
                out,
                primary_only=a.stage == "evaluate-primary",
            )
        elif plan.get("case_notes"):
            from .case_notes import run

            cfg = plan["case_notes"]
            run(plan, complete, out, cfg[a.stage], cfg["workers"][a.stage], reuse)
        else:
            induce(plan, complete, out)
    except Exception as exc:
        save(
            out / "status.json", dict(status, state="failed", error=type(exc).__name__)
        )
        raise
    save(out / "status.json", dict(status, state="complete"))


if __name__ == "__main__":
    main()
