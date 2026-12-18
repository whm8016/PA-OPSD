"""Offline tokenizer and stored rollout checks. Never instantiate an LM."""

import argparse
from pathlib import Path

from .prepare import ORIGINAL, PACKET_SHA, ROOT
from .train import check, data, load, op, reward, tokens_for


def audit(inputs, tokenizer, out):
    root = inputs
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    summary = {
        "rating_tokens": reward.symbols(tok),
        "eos": tok.eos_token_id,
        "arms": {},
    }
    rows, dev = load(root, "epi")
    ids = [r["id"] for r in rows]
    prompts, teachers = zip(*(tokens_for(tok, r) for r in rows))
    dev_ids = [r["id"] for r in dev]
    dev_tokens = [op.ids(tok, r["public"]) for r in dev]
    check(max(map(len, dev_tokens)) + 192 <= 32768, "dev context")
    summary["dev_max"] = max(map(len, dev_tokens))
    for arm in ("sft", "vanilla", "grpo", "epi", "epi420", "fixed"):
        panel, _ = load(root, arm)
        encoded = [tokens_for(tok, r) for r in panel]
        if arm != "epi420":
            check([p for p, _ in encoded] == list(prompts), "same inputs")
        if arm == "sft":
            check(
                all(
                    tok.decode(s[:-1]) == r["content"] and s[-1] == tok.eos_token_id
                    for r, (_, s) in zip(panel, encoded, strict=True)
                ),
                "SFT round trip",
            )
            summary["sft_over_192"] = sum(len(s) > 192 for _, s in encoded)
        summary["arms"][arm] = {
            "n": len(panel),
            "max_prompt": max(len(p) for p, _ in encoded),
            "max_aux": max(len(s or []) for _, s in encoded),
        }
    for arm in ("online", "repeat", "fixed", "base"):
        src = (
            ORIGINAL / arm
            if arm != "base"
            else ROOT / "router_content_bupt21592_20261212_r4/extended1/base"
        )
        generated = data.read_jsonl(src / "generate/responses.jsonl")
        conf = data.read_json(src / "generate/config.json")
        check(
            conf["manifest"] == PACKET_SHA
            and conf["greedy"]
            and conf["max_new_tokens"] == 192
            and conf["batch_size"] == 4
            and conf["base_revision"] == "a09a35458c702b33eeacc393d103063234e8bc28",
            "generation settings",
        )
        check(
            [r["id"] for r in generated] == dev_ids
            and [r["prediction"] for r in generated] == [r["prediction"] for r in dev],
            "dev IDs or predictions",
        )
        summary[arm] = {
            "dev_matching": len(generated),
            "prompt_tokens_saved": arm != "base",
        }
        if arm == "base":
            continue
        check([r["prompt"] for r in generated] == dev_tokens, "dev tokens")
        roll = data.read_jsonl(src / "rollouts.jsonl")
        check(
            [r["id"] for r in roll] == ids
            and [r["prompt"] for r in roll] == list(prompts)
            and [r["teacher"] for r in roll] == list(teachers),
            "old training tokens",
        )
        scores = data.read_jsonl(src / "evaluation/scores.jsonl")
        cfg = data.read_json(src / "evaluation/config.json")
        check(cfg["judge"] == "deepseek-v4-flash" and len(scores) == 280, "judge")
        for key in ("BASE", arm):
            check(
                data.digest(Path(cfg["paths"][key])) == cfg["sha256"][key],
                "response changed",
            )
            matched = [r for r in scores if r["arm"] == key]
            check(sorted(r["id"] for r in matched) == sorted(dev_ids), "scores")
            check(
                all(
                    all(
                        1 <= r["content_scores"][axis + "_score"] <= 5
                        for axis in (
                            "history",
                            "strategy",
                            "coherence",
                            "comprehension",
                        )
                    )
                    for r in matched
                ),
                "axes",
            )
        scores = matched
        summary[arm].update(
            training_matching=len(roll),
            scores=len(scores),
            cap_without_eos=sum(
                len(r["tokens"]) == 64 and r["tokens"][-1] not in (151643, 151645)
                for r in roll
            ),
        )
    check(not out.exists(), "output exists")
    data.write_json(out, summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("inputs", "tokenizer", "out"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
