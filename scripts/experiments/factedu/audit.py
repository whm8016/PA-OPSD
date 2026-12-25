"""Offline replay of FactEdu calls. Never launch a worker or contact a provider."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from . import batch, corrector, evidence
from .batch import read, sha
from .evidence import require
from .reparse import recovered


STAGES = ("original", "rewrite", "verify", "blind")
TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")
PRIOR_SHA = "8b20020d9d662eac7de009de79b3fbd09bbaa7e24907eaa1bc531178a5d34213"


def exact(actual, expected, context):
    # Python considers False and 0 equal; the verdict schema does not.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"replay mismatch: {context}")


def usage(response):
    values = response.get("usage") or {}
    if not all(values.get(k) is not None for k in TOKENS):
        return None
    tokens = {key: values[key] for key in TOKENS}
    require(all(type(v) is int and v >= 0 for v in tokens.values()), "invalid token counts")
    require(tokens["prompt_tokens"] + tokens["completion_tokens"] == tokens["total_tokens"],
            "inconsistent usage")
    return tokens


def parse_response(response, row, parser):
    require(response["model"] == batch.MODEL and len(response["choices"]) == 1, "response model/choices")
    choice = response["choices"][0]
    finish = choice["finish_reason"]
    text = choice["message"]["content"]
    if finish != "stop" or not text:
        return finish or "incomplete", None, None
    try:
        data = parser(row, text)
    except (ValueError, TypeError, AttributeError, KeyError, AssertionError) as exc:
        return f"parse_{type(exc).__name__}", None, None
    return "valid", text, data


def configuration(work, stage, prompts, input_digest):
    cfg = read(work / "config.json")
    expected = dict(model=batch.MODEL, url=batch.URL, cap=batch.CAP, input_sha=input_digest,
                    prompt_sha=sha(prompts), console=False, retries=0)
    exact({k: cfg[k] for k in expected}, expected, work.name)
    # A worker can be archived next to its calls when the transport is updated.
    required = ["batch.py", "critic.py", "evidence.py"]
    if stage == "rewrite":
        required.extend(("rewrite.py", "guard.py"))
    if stage == "blind":
        required.append("blind.py")
    if stage == "duo":
        required.append("duo.py")
    for name in required:
        code = work / name
        if not code.exists():
            code = Path(__file__).with_name(name)
        require(sha(code) == cfg["sources"][name], f"worker code changed: {work.name}/{name}")
    return cfg


def attempt(path, job, cfg, previous, completed):
    row, messages, parser = job
    i = row["i"]
    require(i not in completed, f"resampled valid answer {path}")
    limit = 7 if path.parent.name.startswith("blind_") else 4
    require(path.stem == f"{i:03d}_{previous + 1}" and previous < limit, f"attempt order {path}")
    item = read(path)
    expected = dict(i=i, messages=messages, model=batch.MODEL, temperature=0,
                    response_format={"type": "json_object"}, extra_body={"thinking": {"type": "disabled"}})
    exact({k: item[k] for k in expected}, expected, path)
    transport_keys = {"start", "max_tokens", "stream", "stream_options", "reasoning_effort"}
    require(set(item) <= set(expected) | transport_keys, "unexpected request fields")
    require(item["start"] >= cfg["time"], "claim predates batch")
    response_file = path.with_suffix(".response")
    error_file = path.with_suffix(".error")
    status, text, data, tokens = "pending", None, None, None
    if response_file.exists():
        response = read(response_file)
        status, text, data = parse_response(response, row, parser)
        tokens = usage(response)
    if path.with_suffix(".reparsed").exists():
        require(error_file.exists() and read(error_file)["error"] == "ValueError",
                "missing original parser error")
        require(path.parent.name.startswith("original_") and data is not None,
                "unexpected recovery")
        exact(recovered(row, response), data, "multi-event recovery")
        output = batch.ROOT / "original" / f"{i:03d}.json"
        exact(read(path.with_suffix(".reparsed")),
              dict(source=sha(response_file), parsed=sha(output)), "reparse receipt")
        status = "reparsed"
    elif error_file.exists():
        require(data is None, f"accepted response marked as error {path}")
        error = read(error_file)
        require(error["at"] >= item["start"], "error predates request")
        if not response_file.exists():
            status = f"{error['error']}_{error['status']}"
    elif data is None:
        status = "pending"
    return dict(status=status, text=text, data=data, tokens=tokens,
                stream=item.get("stream", False), limit=item["max_tokens"])


def stage_check(stage, rows, work_dirs, input_digest, offset):
    folder = batch.ROOT / stage
    prompts = folder / "prompts.json"
    dependency = {"rewrite": "original", "verify": "rewrite", "blind": "rewrite",
                  "duo": "rewrite"}.get(stage)
    cohort = batch.stage_rows(stage, rows)
    available = batch.ready_rows(stage, cohort)
    jobs = {r["i"]: (r, msg, parser) for r, msg, parser in batch.assemble(stage, available)}
    all_ids = {r["i"] for r in cohort}
    totals, reasons, counts, settings = Counter(), Counter(), Counter(), Counter()
    valid, pending, errors = {}, set(), []
    missing_usage = 0
    failed_usage = Counter()
    begin, end = None, None
    for work in work_dirs:
        inputs = work / "prompts.json" if (work / "prompts.json").exists() else prompts
        cfg = configuration(work, stage, inputs, input_digest)
        panel = read(inputs)
        ready = [j["i"] for j in panel]
        require(ready == sorted(set(ready)) and set(ready) <= set(jobs), "invalid ready panel")
        exact(panel, [{"i": i, "messages": jobs[i][1]} for i in ready], inputs)
        start = read(work / "start.json")["at"]
        if begin is None:
            begin = start
        exit_file = work / "exit.json"
        closed = exit_file.exists()
        require(not pending, f"unresolved attempts before {work}")
        paths = list(work.glob("*.claim"))
        if closed:
            for ext in ("response", "error"):
                require(all(p.with_suffix(".claim").exists() for p in work.glob(f"*.{ext}")),
                        f"unclaimed {ext}")
        reparsed = set()
        for path in sorted(paths):
            i = int(path.stem.split("_")[0])
            require(i in ready and i not in pending, f"unknown or pending job {i}")
            if dependency:
                item = jobs[i][0]
                for member in item.get("members", [item]):
                    prior = batch.ROOT / dependency / f"{member['i']:03d}.json"
                    require(prior.stat().st_mtime <= read(path)["start"] + 0.05,
                            "dependent request sent before candidate completion")
            record = attempt(path, jobs[i], cfg, counts[i], valid)
            counts[i] += 1
            status = record["status"]
            settings[f"stream={record['stream']},max_tokens={record['limit']}"] += 1
            if record["tokens"] is None:
                missing_usage += 1
            else:
                totals.update(record["tokens"])
            dest = folder / f"{i:03d}.json"
            if status == "reparsed":
                reparsed.add(i)
                require(dest.exists(), "missing parsed result")
            if status in ("valid", "reparsed") and dest.exists():
                expected = dict(i=i, attempt=str(path.with_suffix("").relative_to(batch.ROOT)),
                                data=record["data"])
                exact(read(dest), expected, dest)
                valid[i] = (jobs[i][1], record["text"], record["data"])
            elif status in ("pending", "valid"):
                status = "pending"
                pending.add(i)
            else:
                errors.append(dict(i=i, status=status, attempt=str(path.relative_to(batch.ROOT))))
                if record["tokens"] is not None:
                    failed_usage.update(record["tokens"])
            reasons[status] += 1
        if closed:
            done = read(exit_file)
            end = done["at"]
            require(not pending, f"unrecorded result after exit {work}")
            if not cfg.get("overlap"):
                require(done["claimed"] == offset + sum(counts.values()), f"claim count {work}")
            expected_ids = set(cfg.get("panel", (r["i"] for r in rows)))
            exact(done["missing"], sorted((expected_ids - valid.keys()) | reparsed), work.name)
        else:
            end = None
    missing = sorted(all_ids - valid.keys())
    if end is not None:
        actual_files = {p.name for p in folder.glob("[0-9]*.json")}
        require(actual_files == {f"{i:03d}.json" for i in valid}, "extra or missing results")
    calls = sum(counts.values())
    info = dict(calls=calls, retries=calls - len(counts), valid=len(valid), missing=missing,
                pending=sorted(pending), failed=len(errors), errors=errors, status=dict(reasons),
                usage=dict(totals), failed_usage=dict(failed_usage), missing_usage=missing_usage,
                settings=dict(settings),
                start=begin, end=end, seconds=round((end or time.time()) - begin, 2),
                prompt_sha=sha(inputs), complete=end is not None and not missing)
    return info, valid


def replay_pipeline(row, verified):
    """Regenerate all three pre-blind steps, without a reference argument."""
    calls = iter(STAGES[:3])

    def complete(messages):
        stage = next(calls)
        sent, raw, _ = verified[stage][row["i"]]
        exact(messages, sent, f"isolated {stage} {row['i']}")
        return raw

    replay = corrector.correct(row, complete)
    require(next(calls, None) is None, "skipped pre-blind call")
    for stage, key in zip(STAGES[:3], ("original", "candidate", "verify"), strict=True):
        exact(replay[key], verified[stage][row["i"]][2], f"isolated {stage} result")


def check(partial=False):
    """Read-only replay. By default require four closed, fully populated stages."""
    root = batch.ROOT
    prior = root.parent / "reliable128_20261221_r1/final01/calls.jsonl"
    require(sha(prior) == PRIOR_SHA, "old budget ledger changed")
    prior_calls = len(prior.read_text(encoding="utf8").splitlines())
    inputs = read(root / "inputs.json")
    rows = batch.load_rows()
    exact(rows, evidence.build(), "source evidence")
    expected = dict(sha=sha(root / "rows.json"), protocol=sha(root / "预注册.md"),
                    cap=batch.CAP, n=len(rows), q=len({r["qid"] for r in rows}))
    exact(inputs, expected, "inputs")
    workers = sorted(path for path in (root / "calls").iterdir() if path.is_dir())
    schedule = STAGES
    if (root / "groups.json").exists():
        from . import duo
        first = min(root.glob("calls/verify_*/prompts.json"))
        single = {job["i"] for job in read(first)}
        groups = duo.groups(rows, single)
        exact(read(root / "groups.json"), [[m["i"] for m in g["members"]] for g in groups],
              "frozen verification pairs")
        schedule = (*STAGES[:3], "duo", "blind")
    require(all(w.name.partition("_")[0] in schedule for w in workers), "unknown worker stage")
    stages, verified, totals = {}, {}, Counter()
    calls = 0
    isolated = 0
    for stage in schedule:
        work_dirs = [w for w in workers if w.name.startswith(stage + "_") and (w / "config.json").exists()]
        if not work_dirs:
            break
        if stages and not read(work_dirs[0] / "config.json").get("overlap"):
            prev = list(stages.values())[-1]
            require(prev["complete"] and read(work_dirs[0] / "start.json")["at"] >= prev["end"],
                    "stage launched before previous stage closed")
        if stage == "blind" or (stage == "verify" and (root / "frozen.json").exists()):
            pins = {str(r["i"]): sha(root / "rewrite" / f"{r['i']:03d}.json") for r in rows}
            exact(read(root / "frozen.json"), pins, "frozen candidates")
            if stage == "blind":
                require((root / "frozen.json").stat().st_mtime <= read(work_dirs[0] / "config.json")["time"] + 0.05,
                        "blind stage predates candidate freeze")
        info, valid = stage_check(stage, rows, work_dirs, inputs["sha"], calls)
        calls += info["calls"]
        totals.update(info["usage"])
        stages[stage], verified[stage] = info, valid
        if stage == "verify":
            for row in rows:
                if row["i"] in valid:
                    replay_pipeline(row, verified)
                    isolated += 1
        if stage == "duo":
            for graphs in valid.values():
                for key, graph in graphs[2].items():
                    i = int(key)
                    require(i not in verified["verify"], "duplicate verification")
                    row = rows[i - 1]
                    message = batch.critic.critique(row, verified["rewrite"][i][2])
                    verified["verify"][i] = message, json.dumps(graph), graph
                    replay_pipeline(row, verified)
                    isolated += 1
    complete = len(stages) == len(schedule) and all(v["complete"] for v in stages.values())
    require(partial or complete, "incomplete experiment; use --partial for an interim snapshot")
    if complete:
        require(calls == len(list(root.glob("calls/*/*.claim"))), "unaccounted claim")
        require(isolated == len(rows), "incomplete isolated pipeline replay")
    require(calls <= batch.CAP and prior_calls + calls <= 1000, "budget exceeded")
    return dict(model=batch.MODEL, url=batch.URL, cap=batch.CAP, calls=calls,
                prior_calls=prior_calls, task_calls=prior_calls + calls, complete=complete,
                retries=sum(v["retries"] for v in stages.values()),
                valid=sum(v["valid"] for v in stages.values()), material_replays=isolated,
                isolated_replays=stages.get("verify", {}).get("valid", 0),
                failed=sum(v["failed"] for v in stages.values()),
                pending=sum(len(v["pending"]) for v in stages.values()),
                candidate_sha=sha(root / "frozen.json") if (root / "frozen.json").exists() else None,
                missing_usage=sum(v["missing_usage"] for v in stages.values()),
                usage=dict(totals), stages=stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    print(json.dumps(check(parser.parse_args().partial), ensure_ascii=False, indent=2))
