"""Freeze the strict-past temporal and within-concept correct/incorrect comparison."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from . import prepare as old
from .prepare_followup import verified_rows


def select_pair(sample, queries):
    history = sample["history_info"]
    current = old.evidence.fields(sample["question_info"])
    events = {}
    for pos, text in enumerate(history, 1):
        event = old.evidence.fields(text)
        gap = old.evidence.recency(current["date"], event["date"])
        if gap is None or gap < 0:
            raise ValueError(f"Invalid history time: {sample['_key']} at {pos}")
        if gap > 0:
            events[pos] = event
    positions = list(events)
    strict = dict(sample, history_info=[history[p - 1] for p in positions])
    _, trace = old.sample_inputs(strict, queries)
    baseline = [positions[i - 1] for i in trace["temporal_positions"]]
    named = {positions[i - 1] for i in trace["named_positions"]}
    budget = len(baseline)

    def newest(pos):
        return events[pos]["date"], pos

    options = []
    for tag in current["concepts"]:
        group = [p for p, row in events.items() if tag in row["concepts"]]
        right, wrong = [
            sorted((p for p in group if events[p]["result"] == outcome), key=newest, reverse=True)
            for outcome in ("正确", "错误")
        ]
        if right and wrong and len(named | {right[0], wrong[0]}) <= budget:
            options.append((len(group), tag, right, wrong))
    if not options:
        return baseline, baseline, None
    _, tag, right, wrong = min(options)
    selected = named | {right[0], wrong[0]}
    for rank in range(1, max(len(right), len(wrong))):
        for group in (right, wrong):
            if rank < len(group) and len(selected) < budget:
                selected.add(group[rank])
    selected.update(sorted(set(baseline) - selected, key=newest, reverse=True)[: budget - len(selected)])
    assert len(selected) == budget and named <= selected <= events.keys()
    return baseline, sorted(selected), tag


def prepare(out, tokenizer_dir):
    follow = old.ROOT / "outputs/pa_opsd/training_free_memory/followup_gold140_20261125_verified"
    run = follow / "autodl_4090_49862_20261126/runs/followup_full"
    prior = old.read_json(follow / "manifest.json")
    base = old.read_json(old.BUNDLE / "manifest.json")
    pin = old.verify_pins(old.BUNDLE, base, tokenizer_dir)
    receipts = dict(line.split("\t", 1) for line in (run / "run.tsv").read_text().splitlines())
    service = old.read_json(run / "service.json")
    binding = old.read_json(old.ROOT / "outputs/pa_opsd/proposal_evidence_20261127/dk/temporal.binding.json")
    if (os.environ.get("PYTHONHASHSEED") != "0" or receipts["manifest_sha256"] != old.digest(follow / "manifest.json")
            or receipts["model"] != old.BASE_NAME or receipts["temperature"] != "0" or receipts["max_tokens"] != "3000"
            or receipts["python_hash_seed"] != "0" or prior["base_revision"] != pin["revision"]
            or prior["inference"] != old.EVAL or prior["upstream_commit"] != old.COMMIT
            or service["base_revision"] != pin["revision"] or service["vllm_version"] != old.VLLM_VERSION
            or service["manifest_sha256"] != receipts["manifest_sha256"]
            or service["dtype"] != old.EVAL["dtype"] or service["max_model_len"] != old.EVAL["max_model_len"]
            or prior["split_manifest_sha256"] != old.digest(old.SPLIT)
            or prior["base_manifest_sha256"] != old.digest(old.BUNDLE / "manifest.json")
            or binding["pred"] != old.digest(run / "temporal.jsonl")):
        raise ValueError("Frozen source or generation settings differ")
    queries = verified_rows(follow, prior, "queries_only.jsonl")
    archived = verified_rows(follow, prior, "full.temporal.jsonl")
    samples = old.index(old.rows(old.BUNDLE / "inputs.jsonl"), "_key")
    preds = old.index(old.rows(run / "temporal.jsonl"), "_key")
    ids = base["ids"]
    expected = set(ids)
    if len(ids) != 140 or len(expected) != 140 or any(
        keys != expected for keys in (
            set(old.read_json(old.SPLIT)["ids"]["validation"]),
            queries.keys(), samples.keys(), archived.keys(), preds.keys(),
        )
    ):
        raise ValueError("Incomplete or mismatched development IDs")
    upstream = old.load_upstream(old.BUNDLE)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    audit, inputs, pending = [], {"temporal": [], "contrast": []}, {"temporal": [], "contrast": []}
    counts = Counter()
    for key in ids:
        sample = samples[key]
        a, b, tag = select_pair(sample, queries[key])
        previous = upstream._build_prompts(archived[key], queries[key])
        row = {"_key": key, "concept": tag, "positions": {}, "tokens": {}, "source": {}, "prompt_sha256": {}}
        for arm, positions in (("temporal", a), ("contrast", b)):
            item = dict(archived[key], history_info=[sample["history_info"][p - 1] for p in positions])
            assert upstream._sample_key(item) == key
            prompt = upstream._build_prompts(item, queries[key])
            row["positions"][arm] = positions
            row["prompt_sha256"][arm] = hashlib.sha256(json.dumps(prompt, ensure_ascii=False).encode()).hexdigest()
            row["tokens"][arm] = old.prompt_tokens(tok, upstream, item, queries[key])
            source = "generate"
            if prompt == previous:
                source = "archived_temporal"
            elif arm == "contrast" and row["prompt_sha256"][arm] == row["prompt_sha256"]["temporal"]:
                source = "same_sample_temporal"
            row["source"][arm] = source
            counts[source] += 1
            if source == "generate":
                pending[arm].append(item)
            inputs[arm].append(item)
        audit.append(row)
    members = {name: Path(old.__file__).with_name(name) for name in ("service.py", "run_inference.sh")}
    members.update({f"upstream/{n}": old.BUNDLE / "upstream" / n for n in old.UPSTREAM_FILES})
    members["base_model.json"] = old.BUNDLE / "base_model.json"
    members["queries_only.jsonl"] = follow / "queries_only.jsonl"
    for arm, full in inputs.items():
        old.write_rows(out / f"all.{arm}.jsonl", full)
        for scope, items in (("full", pending[arm]), ("smoke", pending[arm][:2])):
            name = f"{scope}.{arm}.jsonl"
            old.write_rows(out / name, items)
            members[name] = out / name
    old.write_rows(out / "routing.jsonl", audit)
    manifest = {k: prior[k] for k in ("inference", "upstream_commit", "base_revision", "base_model", "vllm_version", "workers")}
    manifest.update(ids=ids, arm_order=list(inputs), status="inputs_only", counts=dict(counts),
                    changed=sum(r["positions"]["temporal"] != r["positions"]["contrast"] for r in audit),
                    pending={arm: len(items) for arm, items in pending.items()},
                    routing_sha256=old.digest(out / "routing.jsonl"), archived_predictions_sha256=binding["pred"],
                    source_sha256=old.digest(Path(__file__)), previous_manifest_sha256=receipts["manifest_sha256"])
    old.write_inference_bundle(out, members, manifest)
    print(manifest["changed"], manifest["counts"], manifest["pending"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "inputs"
        staged.mkdir()
        prepare(staged, args.tokenizer)
        staged.rename(args.output)
