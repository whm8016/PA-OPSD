"""Online distillation of tutor-reply preferences from a frozen local Ped-RM."""

import argparse
import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from .benchmark import read, use_tutorrl_template, write
from .benchmark_score import REVISION, REWARD_REVISION
from .train import Experiment, response_logits, snapshot


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_loss(log_means, rewards):
    """The two candidates are complete sequences. Only student log means receive gradients."""
    q = rewards.detach().float().softmax(0)
    return F.kl_div(log_means.float().log_softmax(0), q, reduction="sum")


def mean_logp(net, prefix, tail):
    logits = response_logits(net, prefix, tail)
    tokens = torch.tensor(tail, device=logits.device)
    return -F.cross_entropy(logits, tokens, reduction="mean")


class Reward:
    def __init__(self, folder, repo):
        entry = "reward_model/compute_scaffolding_score.py"
        expected = subprocess.check_output(
            ["git", "-C", str(repo), "show", REVISION + ":" + entry]
        )
        path = repo / entry
        if (
            expected.replace(b"\r\n", b"\n")
            != path.read_bytes().replace(b"\r\n", b"\n")
            or folder.name != REWARD_REVISION
        ):
            raise ValueError("unexpected reward revision")
        spec = importlib.util.spec_from_file_location("local_pair_reward", path)
        self.official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.official)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                folder,
                local_files_only=True,
                num_labels=1,
                torch_dtype=torch.bfloat16,
            )
            .eval()
            .requires_grad_(False)
        )
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)

        def template(*a, **kw):
            return tokenizer.apply_chat_template(*a, **kw, return_dict=False)

        self.rm = SimpleNamespace(
            model=self.model,
            device="cpu",
            tokenizer=SimpleNamespace(apply_chat_template=template),
        )

    @torch.no_grad()
    def score(self, case, text):
        messages = self.official.PreferenceDataLoader._format_conversation(
            None, case, text
        )
        return self.official.RewardModel.get_scores(self.rm, [messages])[0]


def select(rows, per_source, salt):
    groups = {}
    for r in rows:
        groups.setdefault(r["dataset"], []).append(r)
    if len(groups) != 2:
        raise ValueError("expected two training sources")
    sets = [
        sorted(g, key=lambda x: hashlib.sha256((salt + x["group"]).encode()).digest())[
            :per_source
        ]
        for _, g in sorted(groups.items())
    ]
    if any(len(g) != per_source for g in sets):
        raise ValueError("insufficient samples")
    return [r for pair in zip(*sets, strict=True) for r in pair]


def reference_cases(native, original):
    lookup = {}
    rows = read(original / "update.json")
    for case, row in zip(read(native / "training_prompts.json"), rows, strict=True):
        assert case["group"] == row["group"]
        delim = "\n\n[Gold solution to the task]\n"
        note = row["privileged"].rsplit(delim, 1)
        if len(note) != 2:
            raise ValueError("missing training solution")
        lookup[row["group"]] = dict(
            case,
            reference_solution=note[1]
            .removesuffix("\n\n[Next tutor response]\n")
            .strip(),
        )
    return lookup


def model_inputs(tok, text):
    return tok.encode(
        tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )


@torch.no_grad()
def readout(exp, cases, pairs, folder, limit):
    exp.net.eval()
    rows = []
    for c in cases:
        public = model_inputs(exp.tokenizer, c["system_prompt"])
        ids = exp.sample({"public": public}, limit)
        rows.append(
            dict(
                c,
                generated_teacher_utterance=exp.tokenizer.decode(
                    ids, skip_special_tokens=True
                ).strip(),
                reply_ids=ids,
                public_ids_sha256=hashlib.sha256(
                    json.dumps(public).encode()
                ).hexdigest(),
            )
        )
    write(folder / "open.json", rows)
    metrics = []
    for c in pairs:
        chat = "\n".join(t["user"] + ": " + t["text"] for t in c["dialog_history"])
        public = model_inputs(
            exp.tokenizer,
            "Conversation:\n"
            + chat
            + "\nWrite the next tutor reply in at most two sentences.",
        )
        scores = [
            float(
                mean_logp(
                    exp.net,
                    public,
                    exp.tokenizer.encode(c[k], add_special_tokens=False) + [exp.eos],
                )
            )
            for k in ("yes", "no")
        ]
        metrics.append(
            {
                "id": c["id"],
                "logp_yes_no": scores,
                "point": float(scores[0] > scores[1])
                + 0.5 * float(scores[0] == scores[1]),
            }
        )
    write(folder / "human_pairs.json", metrics)


def update(exp, reward, refs, rows, arm, args, out, swap_ids):
    params = [p for p in exp.net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    logs = []
    for i, row in enumerate(rows):
        optimizer.zero_grad(set_to_none=True)
        tails = []
        for j in (0, 1):
            set_seed(args.seed + 2 * i + j)
            tails.append(exp.sample(row, args.rollout_tokens, training=True))
        texts = [
            exp.tokenizer.decode(t, skip_special_tokens=True).strip() for t in tails
        ]
        values = [reward.score(refs[row["group"]], text) for text in texts]
        assert all(torch.isfinite(torch.tensor(values))) and all(tails)
        target = (
            list(reversed(values))
            if arm == "sham" and row["group"] in swap_ids
            else values
        )
        loss = -mean_logp(exp.net, row["public"], row["chosen"])
        record = {
            "group": row["group"],
            "dataset": row["dataset"],
            "step": i + 1,
            "gold_ce": float(loss.detach()),
            "reward": values,
            "target": target,
            "texts": texts,
            "sampled_ids": tails,
            "hit_rollout_limit": [len(t) == args.rollout_tokens for t in tails],
            "ended_eos": [t[-1] == exp.eos for t in tails],
            "prefix_sha256": hashlib.sha256(
                json.dumps(row["public"]).encode()
            ).hexdigest(),
            "current_policy": True,
            "distinct_text": texts[0] != texts[1],
        }
        if arm != "sft":
            logps = torch.stack([mean_logp(exp.net, row["public"], t) for t in tails])
            kl = pair_loss(logps, torch.tensor(target, device=logps.device))
            if args.short:
                grads = torch.autograd.grad(
                    kl, params, retain_graph=True, allow_unused=True
                )
                flat = pair_loss(logps, torch.zeros_like(logps))
                deviations = torch.autograd.grad(
                    kl - flat, params, retain_graph=True, allow_unused=True
                )
                record["teacher_preference_gradient_vs_uniform"] = float(
                    torch.sqrt(
                        sum(
                            g.float().square().sum()
                            for g in deviations
                            if g is not None
                        )
                    )
                )
                record["pair_gradient_norm"] = float(
                    torch.sqrt(
                        sum(p.float().square().sum() for p in grads if p is not None)
                    )
                )
            record["kl"] = float(kl.detach())
            loss = loss + kl
        loss.backward()
        record["gradient_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not torch.isfinite(loss) or not 0 < record["gradient_norm"] < float("inf"):
            raise ValueError("invalid student update")
        optimizer.step()
        logs.append(record)
        write(out / "steps.json", logs)
    if (
        args.short
        and arm != "sft"
        and not any(
            r["distinct_text"]
            and r["target"][0] != r["target"][1]
            and r["teacher_preference_gradient_vs_uniform"] > 0
            for r in logs
        )
    ):
        raise ValueError("short batch had no directional teacher supervision")


def effective(adapter):
    result = {}
    for name, a in adapter.items():
        if ".lora_A." in name:
            result[name] = (
                adapter[name.replace(".lora_A.", ".lora_B.")].float() @ a.float()
            )
    return result


def execute(args):
    out = args.out
    set_seed(args.seed)
    torch.set_num_threads(4)
    native = args.native
    original = args.original
    manifest = read(native / "manifest.json")
    for k in ("warm", "update"):
        assert manifest["source_files"][k] == file_sha(original / (k + ".json"))
    n = 1 if args.short else 16
    warm = select(read(native / "warm.json"), n, "local-pair-warm-20261212")
    rows = select(read(native / "update.json"), n, "local-pair-update-20261212")
    refs = reference_cases(native, original)
    cases = read(args.cases)
    pairs = read(args.pairs)
    if args.short:
        cases = cases[:2]
        pairs = pairs[:2]
    train_groups = [r["group"] for r in warm + rows]
    if len(set(train_groups)) != len(train_groups) or set(train_groups) & {
        r["group"] for r in cases
    }:
        raise ValueError("overlapping train/evaluation groups")
    write(
        out / "config.json",
        {
            "seed": args.seed,
            "model": str(args.model),
            "base_sha256": file_sha(args.model / "model.safetensors"),
            "runtime_source_sha256": file_sha(Path(__file__)),
            "reward_revision": REWARD_REVISION,
            "cases_sha256": file_sha(args.cases),
            "pairs_sha256": file_sha(args.pairs),
            "template_sha256": file_sha(args.template),
            "warm": [r["group"] for r in warm],
            "update": [r["group"] for r in rows],
            "warm_file_sha256": file_sha(native / "warm.json"),
            "update_file_sha256": file_sha(native / "update.json"),
            "rollout_tokens": args.rollout_tokens,
            "eval_tokens": args.eval_tokens,
            "lr": args.lr,
            "arms": ["sft", "preference", "sham"],
            "short": args.short,
        },
    )
    hargs = SimpleNamespace(
        model=args.model, device="cpu", arms=(), seed=args.seed, lr=args.lr
    )
    exp = Experiment(hargs, {"warm": warm, "update": rows})
    use_tutorrl_template(exp.tokenizer, args.template)
    reward = Reward(args.reward, args.repo)
    teacher_hash = snapshot(reward.model, lambda _: True)
    check = refs[rows[0]["group"]]
    check_text = rows[0]["chosen"]
    check_reward = reward.score(check, check_text)
    warm_dir = out / "warm"
    warm_dir.mkdir()
    exp.train_arm("warm", warm_dir)
    anchor = copy.deepcopy(get_peft_model_state_dict(exp.net))
    anchor_hash = snapshot(exp.net, lambda n: "lora_" in n)
    anchor_ba = effective(anchor)
    trained = exp.rows["update"]
    swaps = set()
    for source in sorted({r["dataset"] for r in rows}):
        choices = sorted(
            [r["group"] for r in rows if r["dataset"] == source],
            key=lambda x: hashlib.sha256(("sham" + x).encode()).digest(),
        )
        swaps.update(choices[: len(choices) // 2])
    # For the two-step smoke use one swapped item, making both possible assignments observable.
    if args.short:
        swaps = {rows[0]["group"]}
    write(out / "shuffled_ids.json", sorted(swaps))
    evidence = {}
    for arm in ("sft", "preference", "sham"):
        folder = out / arm
        folder.mkdir()
        set_peft_model_state_dict(exp.net, anchor)
        assert snapshot(exp.net, lambda n: "lora_" in n) == anchor_hash
        update(exp, reward, refs, trained, arm, args, folder, swaps)
        end_hash = snapshot(exp.net, lambda n: "lora_" in n)
        current = effective(get_peft_model_state_dict(exp.net))
        squared = [
            (2 * (current[n] - anchor_ba[n])).square().sum().item() for n in current
        ]
        assert end_hash != anchor_hash and any(squared)
        evidence[arm] = {
            "start": anchor_hash,
            "end": end_hash,
            "steps": len(trained),
            "effective_BA_change_norm": sum(squared) ** 0.5,
            "changed_layers": sum(a > 0 for a in squared),
            "layers": len(squared),
        }
        exp.net.save_pretrained(folder / "adapter", save_embedding_layers=False)
        readout(exp, cases, pairs, folder, args.eval_tokens)
    assert (
        snapshot(reward.model, lambda _: True) == teacher_hash
        and reward.score(check, check_text) == check_reward
    )
    assert all(
        p.grad is None and not p.requires_grad for p in reward.model.parameters()
    )
    write(
        out / "verification.json",
        {
            "arms": evidence,
            "teacher_sha_before_after": teacher_hash,
            "teacher_check_score": check_reward,
            "reward_calls": 2 * len(rows) * 3 + 2,
            "external_calls": 0,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in (
        "model",
        "native",
        "original",
        "cases",
        "pairs",
        "template",
        "repo",
        "reward",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rollout-tokens", type=int, default=64)
    p.add_argument("--eval-tokens", type=int, default=72)
    p.add_argument("--short", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "status.json", {"state": "running"})
    try:
        execute(args)
    except BaseException as e:
        write(args.out / "status.json", {"state": "failed", "error": repr(e)})
        raise
    write(args.out / "status.json", {"state": "complete"})
