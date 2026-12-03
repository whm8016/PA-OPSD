"""Prepare frozen LongTutor training examples with only English diagnosis tokens labelled."""

import argparse
import hashlib
import importlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.experiments.action_distillation.official import HASHES, PIN
from scripts.experiments.longtutor_reeval import run as archive
from scripts.train_pa_opsd_sft import diagnosis_span

COHORT = "b65d5d6590be1fe55c56640fa5fdf09b5e94e763e3366fc0e3a4efec2bb38583"
BASE_PIN = "4615243560f3bbab291d506a81321565ab489c489c2a7b9b2f8569459a4c79d1"
PREDICTIONS = "86c6c361e2f6222185821c17f5e3780b2568d876a6e15da8f925efc2c1546901"
PROMPT_INDEX = "1e5e3ffae039b99d6d53da9c5b0877d337009f4e07c4e95130be2b056d14b247"
GOLD = "03f72952c60aa3ec016670bbdc0c702f9a97b031b31140191087934469ddf828"
HISTORIES = "630c14139cd4dec21ecc65f2370534a63f17a0a99bb929bb1bcc67575cfe31e8"
LIMIT = 32768


def cohort_hash(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def checked(path, expected):
    if archive.digest(path) != expected:
        raise ValueError(f"Unexpected source hash: {path}")
    return path


def upstream_module(folder):
    names = ("openai_helper", "gpt_memory_diagnose", "eval_ai_tutor")
    for name in names:
        checked(folder / (name + ".py"), HASHES[f"upstream/{name}.py"])
    sys.path.insert(0, str(folder))
    try:
        for name in names:
            module = importlib.import_module(name)
            if Path(module.__file__).resolve().parent != folder:
                raise ValueError(f"Another copy of {name} is loaded")
        return module
    finally:
        sys.path.pop(0)


def selected_lines(path, numbers):
    with path.open(encoding="utf-8") as stream:
        return {n: json.loads(line) for n, line in enumerate(stream, 1) if n in numbers}


def memory_prefix(prediction):
    # The official failure placeholder has no IDs. Retain the case and its three blanks.
    failed = prediction["diagnosis"] == ""
    memory = prediction["memory"]
    if len(memory) != 3:
        raise ValueError("Expected three cached memory slots")
    result = []
    for i, item in enumerate(memory, 1):
        key = f"Q{i}"
        answer = item["answer"]
        if not isinstance(answer, str) or (failed and answer != "") or (not failed and item.get("id") != key):
            raise ValueError("Unexpected official memory alignment")
        result.append({"id": key, "answer": answer})
    return result, failed


def encode(tokenizer, messages, memory, gold):
    if gold not in archive.LABELS:
        raise ValueError("Unknown gold diagnosis")
    # Fields after diagnosis and the closing delimiter cannot influence its causal loss.
    assistant = json.dumps({"memory": memory, "diagnosis": gold}, ensure_ascii=False)
    start, end = diagnosis_span(assistant)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": assistant}], tokenize=False, add_generation_prompt=False
    )
    if not full.startswith(prompt + assistant):
        raise ValueError("Assistant text is not an exact continuation of the inference template")
    start, end = start + len(prompt), end + len(prompt)
    tokens = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids = tokens["input_ids"]
    covered = [i for i, (left, right) in enumerate(tokens["offset_mapping"]) if left < end and right > start]
    if not covered or covered != list(range(covered[0], covered[-1] + 1)) or covered[0] < 1:
        raise ValueError("Missing or discontinuous diagnosis span")
    first, stop = covered[0], covered[-1] + 1
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if (
        first < len(prompt_ids)
        or ids[: len(prompt_ids)] != prompt_ids
        or tokenizer.decode(ids[first:stop], clean_up_tokenization_spaces=False) != gold
    ):
        raise ValueError("Diagnosis token mask includes other content or differs from the gold string")
    if stop > LIMIT or len(prompt_ids) + archive.EVAL["max_tokens"] > LIMIT:
        raise ValueError("Full context exceeds the training or official generation budget")
    return {"input_ids": ids[:stop], "label_start": first, "prompt_tokens": len(prompt_ids)}


def prepare(workspace, tokenizer_dir, out):
    from importlib.metadata import version

    from transformers import AutoTokenizer

    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Launch prepare with PYTHONHASHSEED=0 as in the official reproduction")
    repro = workspace.resolve() / archive.REPRO
    project = workspace.resolve() / "outputs/pa_opsd"
    manifest = archive.read_json(project / "gold_evidence_first/inputs_v1/manifest.json")
    frozen_path = project / "gold_split_20261120/split_manifest.json"
    frozen = archive.read_json(checked(frozen_path, manifest["source_manifest_sha256"]))
    ids = manifest["ids"]["sft"]
    if cohort_hash(ids) != COHORT or len(set(ids)) != 420 or not set(ids) <= set(frozen["ids"]["train"]):
        raise ValueError("Unexpected frozen training IDs")
    if set(ids) & (
        set(frozen["ids"]["test"]) | set(frozen["ids"]["validation"]) | set(manifest["ids"]["stage2"])
    ):
        raise ValueError("Held-out sample in training cohort")
    pin = checked(project / "gold_split_20261120/pa_opsd_gold_20261120/base_model.json", BASE_PIN)
    for name, h in archive.read_json(pin)["config_and_tokenizer_sha256"].items():
        checked(tokenizer_dir / name, h)
    if any(
        (tokenizer_dir / n).exists() for n in ("chat_template.jinja", "chat_template.json", "chat_templates")
    ):
        raise ValueError("Unexpected template override")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, use_fast=True)
    upstream = upstream_module(repro / "upstream/scripts")
    sources = archive.read_json(repro / "preflight.json")
    if (
        sources["upstream_commit"] != PIN
        or sources["gold_input_sha256"] != HISTORIES
        or sources["gold_annotations_sha256"] != GOLD
    ):
        raise ValueError("Wrong LongTutor version")
    train_ids = set(ids)
    positions = archive.index(
        (
            r
            for r in archive.rows(checked(repro / "prompt_checks.jsonl", PROMPT_INDEX))
            if r["_key"] in train_ids
        ),
        "_key",
    )
    numbers = {r["row"] for r in positions.values()}
    histories = selected_lines(checked(repro / "gold_inputs.jsonl", sources["gold_input_sha256"]), numbers)
    annotations = selected_lines(
        checked(repro / "upstream" / archive.GOLD_FILE, sources["gold_annotations_sha256"]), numbers
    )
    pred_path = checked(repro / "autodl_5090_20765/preds.jsonl", PREDICTIONS)
    base = archive.index((r for r in archive.rows(pred_path) if r["_key"] in train_ids), "_key")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as temp:
        bundle = Path(temp) / "inputs"
        bundle.mkdir()
        audit = []
        with (bundle / "train.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for key in ids:
                pos = positions[key]["row"]
                history, gold = histories[pos], annotations[pos]
                if upstream._sample_key(history) != key or gold["_key"] != key:
                    raise ValueError(f"Source ID mismatch: {key}")
                queries = {"memory": [{"query": q["query"]} for q in gold["memory"]]}
                system, user = upstream._build_prompts(history, queries)
                h = hashlib.sha256(json.dumps([system, user], ensure_ascii=False).encode()).hexdigest()
                if h != positions[key]["prompt_sha256"]:
                    raise ValueError(f"Training and official prompt differ: {key}")
                memory, failed = memory_prefix(base[key])
                label = gold["diagnosis"]
                row = encode(tok, upstream.build_messages(system, user), memory, label)
                print(json.dumps(dict(sample_id=key, gold=label, **row)), file=stream)
                audit.append(
                    {
                        "sample_id": key,
                        "gold": label,
                        "prompt_sha256": h,
                        "history": len(history["history_info"]),
                        "blank_failure_prefix": failed,
                        "prompt_tokens": row["prompt_tokens"],
                        "sequence_tokens": len(row["input_ids"]),
                        "label_ids": row["input_ids"][row["label_start"] :],
                    }
                )
        archive.write_rows(bundle / "audit.jsonl", audit)
        archive.write_json(
            bundle / "manifest.json",
            {
                "cohort": COHORT,
                "upstream": PIN,
                "base_pin": BASE_PIN,
                "source_predictions": PREDICTIONS,
                "source_histories": sources["gold_input_sha256"],
                "source_gold": sources["gold_annotations_sha256"],
                "prepare_sha256": archive.digest(Path(__file__)),
                "transformers": version("transformers"),
                "tokenizers": version("tokenizers"),
                "files": {name: archive.digest(bundle / name) for name in ("train.jsonl", "audit.jsonl")},
                "classes": dict(Counter(r["gold"] for r in audit)),
                "max_sequence": max(r["sequence_tokens"] for r in audit),
                "blank_failure_prefixes": sum(r["blank_failure_prefix"] for r in audit),
            },
        )
        bundle.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=archive.ROOT)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    prepare(**vars(parser.parse_args()))
