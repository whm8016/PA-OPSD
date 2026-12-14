"""Controlled, single-device tutor reply distillation with a fixed SFT teacher."""

import argparse
import hashlib
import json
import math
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .prepare import save

ARMS = ("sft", "dpo", "cached", "online", "privileged", "swapped")
GATED_ARMS = ("gated", "random_gate")


def control_gate(rows, seed):
    for source in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == source]
        count = sum(r["gated"] for r in subset)
        ordered = sorted(
            subset,
            key=lambda r: hashlib.sha256(f"{seed}:gate:{r['group']}".encode()).digest(),
        )
        for i, row in enumerate(ordered):
            row["random_gate"] = i < count


def snapshot(net, selector):
    digest = hashlib.sha256()
    for name, p in net.named_parameters():
        if selector(name):
            digest.update(name.encode())
            for chunk in p.detach().reshape(-1).split(2**20):
                digest.update(
                    chunk.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                )
    return digest.hexdigest()


def response_logits(net, prefix, tail, *, input_device=None):
    if not prefix or not tail:
        raise ValueError("prompt and response must contain tokens")
    if len(prefix) + len(tail) > net.config.max_position_embeddings:
        raise ValueError("response exceeds model context")
    ids = torch.tensor([prefix + tail], device=input_device or net.device)
    # Last prompt token predicts response[0]. Last response token has no target here.
    return (
        net(input_ids=ids, use_cache=False, logits_to_keep=len(tail) + 1)
        .logits[0, :-1]
        .float()
    )


def forward_kl(student, teacher):
    return F.kl_div(
        student.log_softmax(-1), teacher.detach().softmax(-1), reduction="batchmean"
    )


def reverse_kl(student, teacher):
    """KL(student || fixed teacher), averaged over the sampled prefix positions."""
    log_student = student.log_softmax(-1)
    log_teacher = teacher.detach().log_softmax(-1)
    return (log_student.exp() * (log_student - log_teacher)).sum(-1).mean()


@contextmanager
def fixed_teacher(net):
    net.set_adapter("teacher")
    try:
        with torch.no_grad():
            yield
    finally:
        net.set_adapter("default")


class Experiment:
    def __init__(self, args, cases):
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
        ).to(args.device)
        self.net = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=8,
                lora_alpha=16,
                lora_dropout=0,
                target_modules=["q_proj", "v_proj"],
            ),
        )
        self.net.eval()
        self.checkpointing = args.device == "cuda"
        if self.checkpointing:
            self.net.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.eos = self.tokenizer.eos_token_id
        self.external = None
        if "strong" in args.arms:
            from .strong_teacher import StrongTeacher

            self.external = StrongTeacher(
                args.teacher_model,
                args.teacher_manifest,
                self.tokenizer,
                self.net,
                args.device,
            )
        self.rows = {}
        for fold, rows in cases.items():
            self.rows[fold] = []
            for row in rows:
                item = dict(row)
                for key in ("public", "privileged", "swapped", "dpo_public"):
                    item[key] = self.tokenizer.encode(row[key], add_special_tokens=True)
                if self.external:
                    for key in {"public", args.strong_teacher_input}:
                        if self.external.tokenizer.encode(row[key]) != item[key]:
                            raise ValueError(
                                f"teacher and student {key} prefix IDs differ"
                            )
                for key in ("chosen", "rejected"):
                    item[key] = (
                        self.tokenizer.encode(row[key], add_special_tokens=False)
                        + [self.eos]
                        if row[key] is not None
                        else None
                    )
                if item["chosen"] == item["rejected"]:
                    raise ValueError("preference pair collapses after tokenization")
                self.rows[fold].append(item)

    def sample(self, row, limit, training=False):
        ids = torch.tensor([row["public"]], device=self.net.device)
        if ids.shape[1] + limit > self.net.config.max_position_embeddings:
            raise ValueError("generation exceeds model context")
        options = {"do_sample": training}
        if training:
            options.update(temperature=0.8, top_p=1.0, top_k=0)
        was_training = self.net.training
        self.net.eval()
        try:
            with torch.no_grad():
                out = self.net.generate(
                    ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=limit,
                    pad_token_id=self.eos,
                    **options,
                )
        finally:
            self.net.train(was_training)
        return out[0, ids.shape[1] :].tolist()

    def sequence_logp(self, row, key, prompt="public"):
        tail = row[key]
        logits = response_logits(self.net, row[prompt], tail)
        return -F.cross_entropy(
            logits, torch.tensor(tail, device=logits.device), reduction="sum"
        )

    def teacher_gate(self, out):
        self.net.eval()
        rows = []
        with fixed_teacher(self.net):
            for row in self.rows["update"]:
                margins = {}
                for variant in ("public", "privileged"):
                    a = self.sequence_logp(row, "chosen", variant) / len(row["chosen"])
                    b = self.sequence_logp(row, "rejected", variant) / len(
                        row["rejected"]
                    )
                    margins[variant] = (a - b).item()
                rows.append(
                    {
                        "group": row["group"],
                        "dataset": row["dataset"],
                        "margins": margins,
                        "gated": margins["privileged"] > max(0.0, margins["public"]),
                    }
                )
        control_gate(rows, self.args.seed)
        save(out / "teacher_gate.json", rows)
        return {r["group"]: r for r in rows}

    def evaluate(self, out):
        self.net.eval()
        rows = []
        with torch.no_grad():
            for row in self.rows["dev"]:
                a = self.sequence_logp(row, "chosen").item() / len(row["chosen"])
                b = self.sequence_logp(row, "rejected").item() / len(row["rejected"])
                ids = (
                    self.sample(row, self.args.eval_tokens)
                    if self.args.generate_pair_replies
                    else []
                )
                reply = (
                    self.tokenizer.decode(ids, skip_special_tokens=True).strip()
                    if self.args.generate_pair_replies
                    else None
                )
                rows.append(
                    {
                        "id": row["id"],
                        "group": row["group"],
                        "chosen_logp_per_token": a,
                        "rejected_logp_per_token": b,
                        "score": float(a > b) + 0.5 * float(a == b),
                        "reply": reply,
                        "token_ids": ids,
                        "hit_budget": len(ids) == self.args.eval_tokens,
                    }
                )
            open_rows = []
            for row in self.rows["open_dev"]:
                ids = self.sample(row, self.args.eval_tokens)
                open_rows.append(
                    {
                        "id": row["id"],
                        "group": row["group"],
                        "dataset": row["dataset"],
                        "is_correct": row["is_correct"],
                        "reply": self.tokenizer.decode(
                            ids, skip_special_tokens=True
                        ).strip(),
                        "token_ids": ids,
                        "hit_budget": len(ids) == self.args.eval_tokens,
                    }
                )
        save(out / "open_dev.json", open_rows)
        save(out / "dev.json", rows)
        return {
            "pairs": len(rows),
            "pair_points": sum(r["score"] for r in rows),
            "nonempty": sum(bool(r["reply"]) for r in rows),
            "pair_replies_requested": self.args.generate_pair_replies,
        }

    def train_arm(self, arm, out):
        self.net.train(self.checkpointing)
        optimizer = torch.optim.AdamW(
            [p for p in self.net.parameters() if p.requires_grad],
            lr=self.args.lr,
            weight_decay=0,
        )
        rows = self.rows["warm" if arm == "warm" else "update"]
        start_time = time.perf_counter()
        cache = []
        if arm == "cached":
            with fixed_teacher(self.net):
                for i, row in enumerate(rows):
                    set_seed(self.args.seed + i)
                    cache.append(
                        self.sample(row, self.args.rollout_tokens, training=True)
                    )
        records = []
        for i, row in enumerate(rows):
            set_seed(self.args.seed + i)
            optimizer.zero_grad(set_to_none=True)
            rec = {
                "public_prompt_tokens": len(row["public"]),
                "group": row["group"],
                "id": row["id"],
                "student_gold_tokens": len(row["chosen"]),
            }
            if arm == "dpo":
                with fixed_teacher(self.net):
                    ref = self.sequence_logp(
                        row, "chosen", "dpo_public"
                    ) - self.sequence_logp(row, "rejected", "dpo_public")
                chosen = self.sequence_logp(row, "chosen", "dpo_public")
                policy = chosen - self.sequence_logp(row, "rejected", "dpo_public")
                # Author normalizes by sum of sample weights, which cancels for a batch of one.
                loss = -F.logsigmoid(self.args.beta * (policy - ref)) - 0.005 * chosen
                rec["rejected_tokens"] = len(row["rejected"])
            else:
                loss = -self.sequence_logp(row, "chosen") / len(row["chosen"])
                rec["gold_ce"] = loss.item()
                if arm not in ("sft", "warm"):
                    tail = (
                        cache[i]
                        if arm == "cached"
                        else self.sample(row, self.args.rollout_tokens, training=True)
                    )
                    variant = arm if arm in ("privileged", "swapped") else "public"
                    if arm in GATED_ARMS:
                        variant = (
                            "privileged" if self.gate[row["group"]][arm] else "public"
                        )
                    if arm == "strong":
                        variant = self.args.strong_teacher_input
                        teacher = self.external.score(row[variant], tail)
                        rec["teacher_prefix_sha256"] = hashlib.sha256(
                            json.dumps(row[variant]).encode("ascii")
                        ).hexdigest()
                    else:
                        with fixed_teacher(self.net):
                            teacher = response_logits(self.net, row[variant], tail)
                    student = response_logits(self.net, row["public"], tail)
                    direction = (
                        self.args.strong_kl_direction if arm == "strong" else "forward"
                    )
                    kl = (
                        reverse_kl(student, teacher)
                        if direction == "reverse"
                        else forward_kl(student, teacher)
                    )
                    trainable = [p for p in self.net.parameters() if p.requires_grad]
                    direct, *adapter_grads = torch.autograd.grad(
                        kl, [student, *trainable], retain_graph=True
                    )
                    kl_adapter_norm = (
                        torch.stack([g.detach().norm() for g in adapter_grads])
                        .norm()
                        .item()
                    )
                    rec.update(
                        teacher_prompt_tokens=len(row[variant]),
                        kl_adapter_grad_norm=kl_adapter_norm,
                        weighted_kl_adapter_grad_norm=abs(self.args.kl_weight)
                        * kl_adapter_norm,
                        rollout=tail,
                        teacher_input=variant,
                        kl=kl.item(),
                        kl_direction=direction,
                        kl_logit_grad_norm=direct.norm().item(),
                        rollout_source="anchor" if arm == "cached" else "current",
                    )
                    loss = loss + self.args.kl_weight * kl
            loss.backward()
            active = [p for p in self.net.parameters() if p.requires_grad]
            if any(
                p.grad is not None
                for n, p in self.net.named_parameters()
                if ".teacher." in n
            ):
                raise RuntimeError("reference teacher accumulated gradients")
            grad = torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
            optimizer.step()
            rec.update(step=i + 1, loss=loss.item(), grad_norm=grad.item())
            rec["elapsed_seconds"] = time.perf_counter() - start_time
            records.append(rec)
            save(out / "steps.json", records)
        return len(rows)

    def run(self, out):
        teacher_base = snapshot(self.net, lambda n: "lora_" not in n)
        warm = out / "warm"
        warm.mkdir()
        parent = self.args.anchor_run
        if parent:
            from safetensors.torch import load_file

            def read(p):
                return json.loads(p.read_text(encoding="utf8"))

            if read(parent / "status.json")["state"] != "complete":
                raise ValueError("anchor run incomplete")
            source = read(parent / "config.json")
            current = read(out / "config.json")
            for key in (
                "model",
                "input_sha256",
                "device",
                "eval_tokens",
                "generate_pair_replies",
                "seed",
                "lr",
                "kl_weight",
                "rollout_tokens",
                "beta",
            ):
                parent_value = (
                    source.get(key, True)
                    if key == "generate_pair_replies"
                    else source[key]
                )
                if key == "input_sha256" and self.args.transfer_update:
                    if (
                        set(parent_value) != set(current[key])
                        or any(
                            value != current[key][fold]
                            for fold, value in parent_value.items()
                            if fold != "update"
                        )
                        or parent_value["update"] == current[key]["update"]
                    ):
                        raise ValueError(
                            "only the update fold may change in a dataset transfer"
                        )
                    continue
                if parent_value != current[key]:
                    raise ValueError("incompatible anchor run: " + key)
            old_verification = read(parent / "verification.json")
            if teacher_base != old_verification["base_sha_before_after"]:
                raise ValueError("anchor base digest mismatch")
            state = load_file(
                parent / "warm/adapter/adapter_model.safetensors", device="cpu"
            )
            set_peft_model_state_dict(self.net, state, adapter_name="default")
            parent_summary = read(parent / "summary.json")
            expected = {v["start"] for v in parent_summary.values() if "start" in v}
            if expected != {snapshot(self.net, lambda n: ".default." in n)}:
                raise ValueError("anchor student digest mismatch")
            base_readout = parent_summary["base"]
            for name in ("dev.json", "open_dev.json"):
                shutil.copy2(parent / "warm" / name, warm / name)
        else:
            base_readout = self.evaluate(warm)
            self.train_arm("warm", warm)
        self.net.save_pretrained(warm / "adapter", save_embedding_layers=False)
        self.net.load_adapter(
            warm / "adapter", adapter_name="teacher", is_trainable=False
        )
        self.net.set_adapter("default")
        anchor = {
            k: v.detach().cpu().clone()
            for k, v in get_peft_model_state_dict(self.net).items()
        }
        teacher_before = snapshot(self.net, lambda n: ".teacher." in n)
        if parent and teacher_before != old_verification["fixed_adapter_sha"]:
            raise ValueError("anchor fixed teacher digest mismatch")
        summary = {"base": base_readout}
        anchor_eval = out / "anchor"
        anchor_eval.mkdir()
        if parent:
            summary["anchor"] = parent_summary["anchor"]
            for name in ("open_dev.json", "dev.json"):
                shutil.copy2(parent / "anchor" / name, anchor_eval / name)
        else:
            summary["anchor"] = self.evaluate(anchor_eval)
        if any(a in GATED_ARMS for a in self.args.arms):
            self.gate = self.teacher_gate(out)
        for arm in self.args.arms:
            path = out / arm
            path.mkdir()
            set_peft_model_state_dict(self.net, anchor, adapter_name="default")
            before = snapshot(self.net, lambda n: ".default." in n)
            steps = self.train_arm(arm, path)
            after = snapshot(self.net, lambda n: ".default." in n)
            teacher_after = snapshot(self.net, lambda n: ".teacher." in n)
            if before == after or teacher_after != teacher_before:
                raise RuntimeError("student update / fixed teacher invariant failed")
            self.net.save_pretrained(
                path / "adapter",
                selected_adapters=["default"],
                save_embedding_layers=False,
            )
            summary[arm] = dict(
                steps=steps,
                start=before,
                end=after,
                teacher_sha=self.external.before if arm == "strong" else teacher_after,
                reference_adapter_sha=teacher_after,
                **self.evaluate(path),
            )
            save(out / "summary.json", summary)
        if snapshot(self.net, lambda n: "lora_" not in n) != teacher_base:
            raise RuntimeError("frozen base weights changed")
        if len({summary[a]["start"] for a in self.args.arms}) != 1:
            raise RuntimeError("arm start mismatch")
        if "strong" in self.args.arms and not any(
            math.isfinite(row["weighted_kl_adapter_grad_norm"])
            and row["weighted_kl_adapter_grad_norm"] > 0
            for row in json.loads((out / "strong" / "steps.json").read_bytes())
        ):
            raise RuntimeError("strong teacher had no effective KL gradient")
        external_receipt = self.external.verify() if self.external else None
        save(
            out / "verification.json",
            {
                "external_teacher": external_receipt,
                "base_sha_before_after": teacher_base,
                "fixed_adapter_sha": teacher_before,
                "common_start": len({summary[a]["start"] for a in self.args.arms}) == 1,
            },
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--arms", nargs="+", choices=ARMS + GATED_ARMS + ("strong",), default=list(ARMS)
    )
    p.add_argument("--teacher-model", type=Path)
    p.add_argument("--teacher-manifest", type=Path)
    p.add_argument(
        "--strong-teacher-input",
        choices=("public", "privileged", "swapped"),
        default="public",
        help="Update-fold prompt for the frozen independent teacher. The student always uses public.",
    )
    p.add_argument("--anchor-run", type=Path)
    p.add_argument(
        "--transfer-update",
        action="store_true",
        help="Explicit dataset comparison: replace the update fold while holding warm/dev/open_dev fixed",
    )
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rollout-tokens", type=int, default=16)
    p.add_argument("--eval-tokens", type=int, default=40)
    p.add_argument(
        "--generate-pair-replies", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument(
        "--strong-kl-direction", choices=("forward", "reverse"), default="forward"
    )
    p.add_argument("--beta", type=float, default=0.3)
    args = p.parse_args()
    if args.strong_teacher_input != "public" and "strong" not in args.arms:
        p.error("privileged independent teacher inputs require the strong arm")
    if args.strong_kl_direction == "reverse" and "strong" not in args.arms:
        p.error("reverse KL requires the independent strong teacher arm")
    if "strong" in args.arms and not (
        math.isfinite(args.kl_weight) and args.kl_weight > 0
    ):
        p.error("the strong arm needs a finite positive KL weight")
    if any(
        ("strong" in args.arms) != bool(option)
        for option in (args.teacher_model, args.teacher_manifest)
    ):
        p.error(
            "--teacher-model and --teacher-manifest are required exactly for the strong arm"
        )
    if args.transfer_update and not args.anchor_run:
        p.error("--transfer-update requires --anchor-run")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "status.json", {"state": "running"})
    try:
        set_seed(args.seed)
        torch.set_num_threads(4)
        cases = {
            k: json.loads((args.data / (k + ".json")).read_text(encoding="utf-8"))
            for k in ("warm", "update", "dev", "open_dev")
        }
        groups = [r["group"] for rows in cases.values() for r in rows]
        if len(set(groups)) != len(groups):
            raise ValueError("repeated exercise across or within splits")
        case_manifest_path = args.data / "manifest.json"
        case_manifest = (
            json.loads(case_manifest_path.read_bytes())
            if case_manifest_path.is_file()
            else {}
        )
        save(
            args.out / "config.json",
            {
                **{
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in vars(args).items()
                },
                "input_sha256": {
                    k: hashlib.sha256(
                        (args.data / (k + ".json")).read_bytes()
                    ).hexdigest()
                    for k in cases
                },
                "deployment_template_sha256": case_manifest.get("template_sha256"),
            },
        )
        Experiment(args, cases).run(args.out)
        save(args.out / "status.json", {"state": "complete"})
    except BaseException as e:
        save(args.out / "status.json", {"state": "failed", "error": str(e)})
        raise


if __name__ == "__main__":
    main()
