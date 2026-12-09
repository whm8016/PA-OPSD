"""Read each complete training case independently, then synthesize frozen prefixes."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

from .attribution import checked, save, subset
from .prepare import timestamp

MAP = """阅读当前完整案例（含全部历史）。对照学生模型的预测和参考诊断，写一条不超过180字的个案观察，说明哪些事实支持或削弱区分回忆失败与步骤错误。不要虚构作答过程。
只返回 JSON：{"status":"observed","note":"个案观察与局限","qids":["历史题号"]}。最多列两个严格早于当前题的、实际出现的历史题号，不用抄引文。没有足够依据可返回 {"status":"insufficient","note":"具体缺少什么","qids":[]}。
"""


def unpack(raw):
    value = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def checkpoint(file, event):
    temporary = file.with_suffix(".partial")
    save(temporary, event)
    temporary.replace(file)


def indexed_reader(row, prompt):
    """Allow a model to point only to real earlier questions after a failed direct citation."""
    history, current = row["problem"].split("\n当前题\n")
    current_tags = [
        s.strip()
        for s in re.split(
            "[,，]", re.search(r"^知识点: (.+)$", current, re.MULTILINE)[1]
        )
    ]
    entries = {}
    candidates = []
    for qid, block in re.findall(
        r"^\[(\d+)\]\n(.*?)(?=^\[\d+\]\n|\Z)", history, re.MULTILINE | re.DOTALL
    ):
        if timestamp(block) >= timestamp(current):
            continue
        alias = entries.setdefault(qid, f"H{len(entries) + 1:03d}")
        tags = re.split("[,，]", re.search(r"^知识点: (.+)$", block, re.MULTILINE)[1])
        skills = [s.strip() for s in tags]
        priority = (
            current_tags[-1] in skills,
            len(set(current_tags) & set(skills)),
            timestamp(block),
        )
        candidates.append(
            (
                priority,
                alias,
                block.split("知识点:")[0].strip()[:100],
                skills[-1],
                re.search(r"^结果: (正确|错误)$", block, re.MULTILINE)[1],
            )
        )
    choices = {alias: qid for qid, alias in entries.items()}
    examples = {}
    for _, alias, question, skill, result in sorted(candidates, reverse=True):
        examples.setdefault(alias, [question, skill, result])
        if len(examples) == 6:
            break
    prompt += (
        "\n现在用索引表完成本案例观察。上方是原始全部历史。只可从下表选至多两个 H 编号作为指针。"
        "示例记录按知识点重合与近期排序；可选表中其他任一严格在先题。不要引用当前题或同一时间的题。"
        '没有可支持的观察时请返回空 refs。只输出 {"refs":["H001"],"note":"基于实际所选记录的观察与局限，180字内"}。'
        "\n完整索引 H编号=题号："
        + " ".join(f"{a}={q}" for a, q in choices.items())
        + "\n部分实际记录："
        + json.dumps(examples, ensure_ascii=False)
    )

    def validate(raw):
        value = unpack(raw)
        refs = value["refs"]
        if not isinstance(refs, list) or len(refs) > 2:
            raise ValueError("refs must be a list with at most two H codes")
        ids = [choices[a] for a in refs]
        return extract(
            row,
            json.dumps(
                {
                    "status": "observed" if ids else "insufficient",
                    "note": value["note"],
                    "qids": ids,
                },
                ensure_ascii=False,
            ),
        )

    return prompt, validate


def extract(row, raw):
    value = unpack(raw)
    note = value["note"]
    ids = value["qids"]
    if (
        value["status"] not in ("observed", "insufficient")
        or not isinstance(note, str)
        or not 1 <= len(note.strip()) <= 180
        or not isinstance(ids, list)
        or len(ids) > 2
        or (value["status"] == "observed" and not ids)
        or (value["status"] == "insufficient" and ids)
    ):
        raise ValueError("Invalid case observation")
    history, current = row["problem"].split("\n当前题\n")
    blocks = re.findall(
        r"^\[(\d+)\]\n(.*?)(?=^\[\d+\]\n|\Z)", history, re.MULTILINE | re.DOTALL
    )
    earlier = [
        (qid, block) for qid, block in blocks if timestamp(block) < timestamp(current)
    ]
    cites = []
    for qid in ids:
        matches = [b for k, b in earlier if k == str(qid)]
        if not matches or any(c["qid"] == str(qid) for c in cites):
            allowed = ",".join(dict.fromkeys(k for k, _ in earlier))
            raise ValueError(
                f"题号 {str(qid)[:25]} 无效或重复。仅可从严格在先题号清单选取相关证据；"
                f"其中没有相关题请写 insufficient。清单：{allowed}"
            )
        for block in matches:
            tags = re.search(r"^知识点: (.+)$", block, re.MULTILINE)[1]
            skills = [tag.strip() for tag in re.split("[,，]", tags)]
            cites.append(
                {
                    "case": row["case"],
                    "qid": str(qid),
                    "time": timestamp(block).isoformat(),
                    "skills": skills,
                    "result": re.search(r"^结果: (正确|错误)$", block, re.MULTILINE)[1],
                    "days": round(
                        (timestamp(current) - timestamp(block)).total_seconds() / 86400,
                        3,
                    ),
                }
            )
    return {
        "case": row["case"],
        "gold": row["gold"],
        "prediction": row["prediction"],
        "current_skills": re.search(r"^知识点: (.+)$", current, re.MULTILINE)[1],
        "status": value["status"],
        "note": note.strip(),
        "citations": cites,
    }


def request(complete, prompt, validate, budgets, file, feedback=""):
    event = {"prompt": prompt, "attempts": [], "status": "invalid", "raw": ""}
    for budget in budgets:
        attempt = {"budget": budget, "feedback": feedback}
        event["attempts"].append(attempt)
        try:
            raw = complete(prompt + feedback, budget)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status not in (408, 429, 500, 502, 503, 504) and type(
                exc
            ).__name__ not in ("APITimeoutError", "APIConnectionError", "TimeoutError"):
                raise
            attempt["error"] = type(exc).__name__
            checkpoint(file, event)
            time.sleep(2)
            continue
        event["raw"] = attempt["raw"] = raw
        try:
            event["value"] = validate(raw)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            attempt["error"] = str(exc)
            feedback = (
                "\n上次输出未通过校验。请根据原文重新生成完整 JSON，校验结果："
                + str(exc)[:1800]
            )
            checkpoint(file, event)
            continue
        event["status"] = "valid"
        break
    checkpoint(file, event)
    return event


def run(plan, complete, out, budgets, workers=1, reuse=None):
    def load_or_request(file, prompt, validate, fallback=None):
        old = reuse / file.name if reuse else None
        bad_cache = None
        feedback = ""
        base_prompt = prompt
        indexed = False
        if old and old.is_file():
            data = old.read_bytes()
            origin = {"path": str(old), "sha256": sha256(data).hexdigest()}
            try:
                event = unpack(data.decode("utf8"))
            except (ValueError, TypeError):
                event = {}
                bad_cache = origin
            if event and fallback and event.get("prompt") != prompt:
                indexed_prompt, indexed_validate = fallback()
                if event.get("prompt") == indexed_prompt:
                    prompt, validate = indexed_prompt, indexed_validate
                    indexed = True
            if event and event.get("prompt") != prompt:
                if file.name.startswith("note_"):
                    raise ValueError("Cached observation prompt differs")
                event = {}
            if event.get("raw"):
                try:
                    verified = validate(event["raw"])
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    bad_cache = origin
                    if fallback and not indexed:
                        prompt, validate = fallback()
                        indexed = True
                    else:
                        feedback = "\n此前保存的回复未通过校验：" + str(exc)[:1800]
                else:
                    event.update(status="valid", value=verified, reused_from=origin)
                    if indexed:
                        event.update(
                            reader="indexed",
                            direct_prompt_sha256=sha256(
                                base_prompt.encode()
                            ).hexdigest(),
                        )
                    checkpoint(file, event)
                    return event
            elif fallback and not indexed and event.get("status") == "invalid":
                prompt, validate = fallback()
                indexed = True
                bad_cache = origin
        event = request(complete, prompt, validate, budgets, file, feedback)
        if fallback and not indexed and event["status"] == "invalid":
            checkpoint(out / ("direct_failure_" + file.name), event)
            prompt, validate = fallback()
            indexed = True
            event = request(complete, prompt, validate, budgets, file)
        if indexed:
            event["reader"] = "indexed"
            event["direct_prompt_sha256"] = sha256(base_prompt.encode()).hexdigest()
        if bad_cache:
            event["replaced_corrupt_cache"] = bad_cache
        checkpoint(file, event)
        return event

    def read(row):
        fields = {k: row[k] for k in ("case", "problem", "prediction", "gold")}
        prompt = (
            MAP
            + plan.get("diagnosis_definitions", "")
            + "\n"
            + json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        )
        file = out / f"note_{row['case']}.json"
        return load_or_request(
            file,
            prompt,
            lambda raw: extract(row, raw),
            lambda: indexed_reader(row, prompt),
        )

    ordered = sorted(
        plan["sources"], key=lambda r: (int(r["case"][1:]), r["case"][0] != "E")
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        events = dict(
            zip((r["case"] for r in ordered), pool.map(read, ordered), strict=True)
        )
    failed = [k for k, event in events.items() if event["status"] != "valid"]
    save(
        out / "coverage.json",
        {
            "planned_cases": len(ordered),
            "valid_cases": len(events) - len(failed),
            "failed_cases": failed,
            "reused_cases": sum("reused_from" in e for e in events.values()),
        },
    )
    for size in plan["sizes"]:
        cases = subset(plan, size)
        selected = [events[r["case"]] for r in ordered if int(r["case"][1:]) <= size]
        file = out / f"pairs_{size}.json"
        if any(e["status"] != "valid" for e in selected):
            save(
                file,
                {
                    "status": "invalid",
                    "reason": "missing_observations",
                    "failed_cases": [r["case"] for r in cases if r["case"] in failed],
                },
            )
            continue
        observations = [e["value"] for e in selected]
        prompt = (
            plan["instruction"]
            + "\n以下是全部案例的逐例观察，含证据不足的案例。比较共性与反例。"
            "仅能引用表内已核验的 case、qid、result，skill 从对应 skills 列表中逐字选一项；知识点相近不代表已经掌握。"
            "若无法归纳，返回 insufficient。\n"
            + json.dumps(observations, ensure_ascii=False)
        )

        def validate(raw, cases=cases, observations=observations):
            rule = checked(raw, cases, plan["citation_schema"])
            if rule:
                available = [c for obs in observations for c in obs["citations"]]
                for cite in unpack(raw)["citations"]:
                    if not any(
                        all(
                            str(cite[k]) == str(a[k]) for k in ("case", "qid", "result")
                        )
                        and cite["skill"] in a["skills"]
                        for a in available
                    ):
                        raise ValueError(
                            "Synthesis cited evidence outside the observations"
                        )
            return rule

        def indexed_synthesis(observations=observations, validate=validate):
            return synthesis_reader(
                observations, plan.get("diagnosis_definitions", ""), validate
            )

        event = load_or_request(
            out / f"synthesis_{size}.json", prompt, validate, indexed_synthesis
        )
        if event["status"] == "valid":
            if event.get("reader") == "indexed":
                event["rule_json"] = event["value"]
                event["value"] = validate(event["rule_json"])
            event.update(
                status="cited" if event["value"] else "insufficient",
                rule=event["value"],
            )
        save(file, event)


def synthesis_reader(observations, definitions, validate):
    references = {}
    table = []
    for obs in observations:
        evidence = []
        for item in obs["citations"]:
            ref = f"R{len(references) + 1}"
            references[ref] = item
            evidence.append(
                [ref, item["qid"], item["skills"], item["result"], item["days"]]
            )
        table.append(
            [
                obs["case"],
                obs["gold"],
                obs["prediction"],
                obs["current_skills"],
                obs["status"],
                obs["note"],
                evidence,
            ]
        )
    prompt = (
        "下面每一行是一个独立学生案例。依据全部行判断，能否提出一条区分回忆失败与步骤错误的可检验经验。"
        "请写明可观察条件及例外。案例冲突或证据不够可直接弃答。不要把单次判对等同于掌握。"
        '仅返回简短 JSON。弃答写 {"status":"insufficient"}。有规则时写 '
        '{"status":"rule","rule":"180字以内的通用经验，不含编号","refs":["R1","R2"]}。'
        "refs 从有实际证据的误诊 E 和步骤命中 C 各至少选一个，不需重抄题号或知识点。"
        "\n列顺序：案例、参考、旧预测、当前技能、观察状态、观察、证据列表。证据依次为索引、题号、技能、正误、间隔天数。\n"
        + definitions
        + "\n"
        + json.dumps(table, ensure_ascii=False, separators=(",", ":"))
    )

    def resolve(raw):
        v = unpack(raw)
        if v == {"status": "insufficient"}:
            return json.dumps(v)
        if (
            v["status"] != "rule"
            or not isinstance(v["refs"], list)
            or re.search(r"\b[RH]\d+\b", v["rule"], flags=re.ASCII)
        ):
            raise ValueError("Invalid indexed synthesis")
        cites = []
        for ref in v["refs"]:
            evidence = references[ref]
            cite = {key: evidence[key] for key in ("case", "qid", "result")}
            cite["skill"] = evidence["skills"][-1]
            cites.append(cite)
        canonical = json.dumps(
            {"status": "rule", "rule": v["rule"], "citations": cites},
            ensure_ascii=False,
        )
        validate(canonical)
        return canonical

    return prompt, resolve
