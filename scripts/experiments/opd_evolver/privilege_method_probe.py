"""Read-only teacher comparison at a matched, officially prompted diagnosis position."""

import argparse
import hashlib
import math
import shutil
from pathlib import Path

from . import diagnosis_privilege_data as data
from . import slow_cycle_data as shared

R3 = shared.ROOT / "diagnosis_privilege_20261208_r3/data"
CACHE = shared.ROOT / "official_diagnosis_420/inputs"
VIEWS = ("public", "gold", "control", "cited")


def control_facts(row, tokenizer):
    if not row["facts"]:
        return [], []
    from scipy.optimize import linear_sum_assignment

    _, current, blocks = shared.history_parts(row["problem"])
    excluded = {b.splitlines()[0] for b in [current, *row["facts"]]}
    pool = [
        b
        for b in blocks
        if b.splitlines()[0] not in excluded
        and shared.timestamp(b) < shared.timestamp(current)
    ]

    def length(b):
        return len(tokenizer.encode(b, add_special_tokens=False))

    facts = row["facts"]
    now = shared.timestamp(current)
    sizes = {b: length(b) for b in [*pool, *facts]}
    hours = {b: (now - shared.timestamp(b)).total_seconds() / 3600 for b in sizes}

    def distances(a, b):
        return (
            abs(sizes[a] - sizes[b]) / max(8, 0.1 * sizes[a]),
            abs(hours[a] - hours[b]) / max(1, 0.25 * hours[a]),
        )

    def cost(a, b):
        delta = distances(a, b)
        # One extra failed match costs more than all bounded tie-breakers combined.
        return (
            int(max(delta) > 1) * (len(facts) + 1) + sum(x / (1 + x) for x in delta) / 2
        )

    ai, bi = linear_sum_assignment([[cost(a, b) for b in pool] for a in facts])
    if len(ai) != len(facts):
        raise ValueError("Missing same-student control")
    matched = [pool[j] for j in bi]
    quality = [
        {
            "cited": a.splitlines()[0],
            "control": b.splitlines()[0],
            "cited_hours": hours[a],
            "control_hours": hours[b],
            "cited_tokens": sizes[a],
            "control_tokens": sizes[b],
            "within_calipers": max(distances(a, b)) <= 1,
        }
        for a, b in zip(facts, matched, strict=True)
    ]
    return sorted(matched, key=blocks.index), quality


def prepare(out, tokenizer_dir):
    from transformers import AutoTokenizer

    from scripts.experiments.diagnosis_probe.run import candidate_tokens

    data.checked(
        R3 / "manifest.json",
        "7188b30189b5a0fb78a1905217acb2a4c88b628d3a21a5dc673b876bc834adc3",
    )
    data.checked(
        CACHE / "manifest.json",
        "9f61032aac0c8c72e11c8aeaa222ec678675ec6e874f1e554a0dab3f2b432be2",
    )
    for root, names in (
        (R3, ("update.jsonl", "base_verification.json")),
        (CACHE, ("train.jsonl", "audit.jsonl")),
    ):
        cfg = shared.read(root / "manifest.json")
        for name in names:
            data.checked(root / name, cfg["files"][name])
    pin = shared.read(R3 / "base_verification.json")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        data.checked(tokenizer_dir / name, pin["verified"][name])
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    encoded = {r["sample_id"]: r for r in shared.rows(CACHE / "train.jsonl")}
    audit = {r["sample_id"]: r for r in shared.rows(CACHE / "audit.jsonl")}
    candidates = [
        r
        for r in shared.rows(R3 / "update.jsonl")
        if r["id"] in encoded and not audit[r["id"]]["blank_failure_prefix"]
    ]
    panel = []
    for label in shared.LABELS:
        for has_facts, count in ((True, 6), (False, 2)):
            group = [
                r
                for r in candidates
                if r["gold"] == label and bool(r["facts"]) == has_facts
            ]
            if len(group) < count:
                raise ValueError("Insufficient coverage")
            panel.extend(group[:count])
    rows = []
    positions = {r["id"]: i for i, r in enumerate(shared.rows(R3 / "update.jsonl"))}
    trailer, training_paths = candidate_tokens(tok, shared.SUFFIX)
    for r in panel:
        cache = encoded[r["id"]]
        ids = cache["input_ids"]
        n = cache["prompt_tokens"]
        start = cache["label_start"]
        public = tok.decode(ids[:n], clean_up_tokenization_spaces=False)
        head, sep, rest = public.rpartition("<|im_end|>")
        if not sep or rest != "\n<|im_start|>assistant\n" or r["gold"] != cache["gold"]:
            raise ValueError("Unexpected chat boundary or label")
        prefix = ids[n:start]
        # Restored from the frozen base model's three memory answers, never from target memory.
        suffix = tok.decode(prefix, clean_up_tokenization_spaces=False)
        paths = {}
        for lab in shared.LABELS:
            full = tok.encode(public + suffix + lab, add_special_tokens=False)
            if full[:start] != ids[:start] or len(full) <= start:
                raise ValueError("Unstable candidate boundary")
            paths[lab] = full[start:]
        if paths[r["gold"]] != ids[start:] or len({p[0] for p in paths.values()}) != 4:
            raise ValueError("Wrong action tokens")
        ctrl, quality = control_facts(r, tok)
        train_views = {
            v: data.tokens(
                tok,
                dict(r, facts=ctrl) if v == "control" else r,
                {"control": "gold_evidence", "cited": "gold_evidence"}.get(v, v),
                None,
            )
            for v in VIEWS
        }
        if (
            training_paths != paths
            or max(map(len, train_views.values()))
            + shared.EVIDENCE_TOKENS
            + len(trailer)
            + max(map(len, paths.values()))
            > 32768
        ):
            raise ValueError("Training action boundary or budget changed")
        encoded_views = {}
        for view in VIEWS:
            extra = "" if view == "public" else "\n训练参考诊断：" + r["gold"]
            facts = {"control": ctrl, "cited": r["facts"]}.get(view, [])
            if facts:
                extra += "\n供教师核对的历史记录：\n" + "\n\n".join(facts)
            prompt_ids = tok.encode(head + extra + sep + rest, add_special_tokens=False)
            if (view == "public" and prompt_ids != ids[:n]) or len(prompt_ids) + len(
                prefix
            ) + max(map(len, paths.values())) > 32768:
                raise ValueError("Public tokens changed or context overflow")
            encoded_views[view] = prompt_ids
        rows.append(
            {
                "id": r["id"],
                "gold": r["gold"],
                "views": encoded_views,
                "training_views": train_views,
                "rollout_seed": shared.SEED + positions[r["id"]],
                "trailer": trailer,
                "prefix": prefix,
                "paths": paths,
                "cited": [b.splitlines()[0] for b in r["facts"]],
                "control": [b.splitlines()[0] for b in ctrl],
                "match_quality": quality,
            }
        )
    out.mkdir(parents=True, exist_ok=False)
    shared.write_rows(out / "panel.jsonl", rows)
    shutil.copyfile(R3 / "base_verification.json", out / "base_verification.json")
    shared.save(
        out / "manifest.json",
        {
            "files": {
                n: shared.digest(out / n)
                for n in ("panel.jsonl", "base_verification.json")
            },
            "cohort": [r["id"] for r in rows],
            "prefix_source": shared.read(CACHE / "manifest.json")["source_predictions"],
        },
    )


def measure(model, ids, paths):
    import torch

    x = torch.tensor([ids], device=model.device)
    result = model.model(input_ids=x, use_cache=True)
    cache = result.past_key_values
    first = (
        model.lm_head(result.last_hidden_state[:, -1:]).float()[0, 0].log_softmax(-1)
    )
    del result
    scores = []
    starts = first[[paths[label][0] for label in shared.LABELS]]
    for label in shared.LABELS:
        seq = torch.tensor(paths[label], device=x.device)
        score = first[seq[0]]
        if len(seq) > 1:
            h = model.model(
                input_ids=seq[:-1].unsqueeze(0), past_key_values=cache, use_cache=True
            )
            logs = model.lm_head(h.last_hidden_state)[0].float().log_softmax(-1)
            score = score + logs.gather(1, seq[1:, None]).sum()
            cache = h.past_key_values
            cache.crop(len(ids))
        scores.append(score.item())
    return {
        "first_distribution": starts.softmax(0).tolist(),
        "first_vocab_mass": starts.exp().sum().item(),
        "string_logprob": scores,
    }


def run(folder, model_dir, out):
    from importlib.metadata import version

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from scripts.experiments.action_distillation.provenance import verified_base

    from .slow_cycle import append, evidence_rollout

    cfg = shared.read(folder / "manifest.json")
    for name, sha in cfg["files"].items():
        data.checked(folder / name, sha)
    verified_base(folder, model_dir)
    panel = shared.rows(folder / "panel.jsonl")
    if [r["id"] for r in panel] != cfg["cohort"] or len(set(cfg["cohort"])) != 32:
        raise ValueError("Panel mismatch")
    out.mkdir(parents=True, exist_ok=False)
    shared.save(
        out / "environment.json",
        {
            "packages": {
                p: version(p) for p in ("torch", "transformers", "accelerate", "peft")
            },
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "dtype": "bfloat16",
            "attention": "sdpa",
            "prefix_sampling": {
                "temperature": 0.7,
                "top_p": 0.9,
                "max_new_tokens": shared.EVIDENCE_TOKENS,
            },
            "rollout_source_sha256": shared.digest(
                Path(__file__).with_name("slow_cycle.py")
            ),
            "input_manifest": shared.digest(folder / "manifest.json"),
        },
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": 0},
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    from statistics import mean

    records = []
    with torch.inference_mode():
        for protocol, r in (
            (protocol, row) for row in panel for protocol in ("r3", "official_memory")
        ):
            y = shared.LABELS.index(r["gold"])
            prompts = r["training_views"] if protocol == "r3" else r["views"]
            prefix = r["prefix"]
            if protocol == "r3":
                prefix = (
                    evidence_rollout(
                        model, tokenizer, prompts["public"], True, r["rollout_seed"]
                    )
                    + r["trailer"]
                )
            views = {}
            for v in VIEWS:
                views[v] = measure(model, prompts[v] + prefix, r["paths"])
                if (
                    not r["cited"]
                    and v in ("control", "cited")
                    and (prompts[v] != prompts["gold"] or views[v] != views["gold"])
                ):
                    raise ValueError(
                        "Fallback inputs or independent forward results differ"
                    )
            rec = {
                "id": r["id"],
                "gold": r["gold"],
                "has_citation": bool(r["cited"]),
                "matched": bool(r["cited"])
                and all(p["within_calipers"] for p in r["match_quality"]),
                "match_quality": r["match_quality"],
                "views": views,
                "protocol": protocol,
                "prefix_ids": prefix,
                "prompt_lengths": {v: len(prompts[v]) for v in VIEWS},
            }
            for v in VIEWS:
                q = views[v]["first_distribution"]
                rec[v + "_class_nll"] = -math.log(q[y])
                rec[v + "_string_nll"] = -views[v]["string_logprob"][y]
                rec[v + "_class_correct"] = q.index(max(q)) == y
                seq = views[v]["string_logprob"]
                rec[v + "_string_correct"] = seq.index(max(seq)) == y
                rec[v + "_entropy"] = -sum(p * math.log(p) for p in q if p)
            rec["target_tv"] = (
                sum(
                    abs(a - b)
                    for a, b in zip(
                        views["cited"]["first_distribution"],
                        views["gold"]["first_distribution"],
                        strict=True,
                    )
                )
                / 2
            )
            append(out / "paired.jsonl", rec)
            records.append(rec)
    summary = {}
    groups = {}
    for protocol in ("r3", "official_memory"):
        subset = [r for r in records if r["protocol"] == protocol]
        groups[protocol + "_cited"] = [r for r in subset if r["has_citation"]]
        groups[protocol + "_fallback"] = [r for r in subset if not r["has_citation"]]
        groups[protocol + "_within_calipers"] = [r for r in subset if r["matched"]]
        for label in shared.LABELS:
            groups[protocol + "_cited_" + label] = [
                r for r in subset if r["has_citation"] and r["gold"] == label
            ]
    for name, group in groups.items():
        if not group:
            summary[name] = {"n": 0}
            continue
        summary[name] = {
            "n": len(group),
            "mean_target_tv": mean(r["target_tv"] for r in group),
            **{
                v: {
                    m: mean(r[v + "_" + m] for r in group)
                    for m in (
                        "class_nll",
                        "string_nll",
                        "class_correct",
                        "string_correct",
                        "entropy",
                    )
                }
                for v in VIEWS
            },
        }
    shared.save(
        out / "summary.json",
        {
            "groups": summary,
            "weight_updates": 0,
            "model_revision": shared.read(folder / "base_verification.json")[
                "base_revision"
            ],
            "input_manifest": shared.digest(folder / "manifest.json"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("out", type=Path)
    prep.add_argument("tokenizer", type=Path)
    gpu = commands.add_parser("probe")
    for field in ("data", "model", "out"):
        gpu.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.out, args.tokenizer)
    else:
        run(args.data, args.model, args.out)
