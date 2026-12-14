"""Single-GPU MathDial probe, common SFT, controlled updates and deployment readout."""

import argparse
import hashlib
import json
import random
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .data import MOVES, SEED, read_jsonl, save


def context(row, condition="public"):
    text = (
        f"Math problem:\n{row['question']}\nStudent's initial work:\n{row['mistake']}"
        f"\nTutoring dialogue so far:\n{row['history']}"
    )
    if condition != "public":
        note = row["confusion" if condition == "correct" else "wrong_confusion"]
        text += f"\nTutor-only reference solution:\n{row['solution']}\nTutor-only confusion note:\n{note}"
    return text


class Tutor:
    def __init__(self, args):
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.device = args.device
        self.net = AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
        ).to(args.device)
        self.net.requires_grad_(False)
        if args.anchor:
            from peft import PeftModel

            self.net = PeftModel.from_pretrained(
                self.net, args.anchor, is_trainable=args.stage in ("B", "C", "D")
            )
        elif args.stage == "sft":
            from peft import LoraConfig, get_peft_model

            self.net = get_peft_model(
                self.net,
                LoraConfig(
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0,
                    target_modules=["q_proj", "v_proj"],
                    task_type="CAUSAL_LM",
                ),
            )
        self.net.eval()  # deterministic logits, gradients still enabled for adapter steps
        labels = [self.tok.encode(c, add_special_tokens=False) for c in "ABCD"]
        if any(len(ids) != 1 for ids in labels) or len({ids[0] for ids in labels}) != 4:
            raise ValueError("action codes must each occupy a distinct single token")
        self.codes = [ids[0] for ids in labels]

    def prompt(self, text):
        ids = self.tok.apply_chat_template(
            [
                {"role": "system", "content": "You are a math tutor."},
                {"role": "user", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        values = self.tok.encode(ids, add_special_tokens=False)
        if len(values) + 96 > min(8192, self.net.config.max_position_embeddings):
            raise ValueError("prompt exceeds verified context window")
        return torch.tensor([values], device=self.device)

    @torch.no_grad()
    def generate(self, text, limit):
        prompt = self.prompt(text)
        result = self.net.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=False,
            max_new_tokens=limit,
            pad_token_id=self.tok.eos_token_id,
        )
        tail = result[0, prompt.shape[1] :].tolist()
        return self.tok.decode(tail, skip_special_tokens=True).strip(), tail

    def judgment(self, row):
        return self.generate(
            context(row)
            + "\nIn one short private sentence, identify what the learner now needs.",
            40,
        )

    def action(self, row, thought, condition="public"):
        prompt = self.prompt(
            context(row, condition) + f"\nYour tentative judgment: {thought}\n"
            "Choose the next tutor move. A = focus on a step of this problem; B = probe a concept with a related "
            "question; C = tell or explain; D = generic feedback or encouragement. Output one letter."
        )
        logits = (
            self.net(prompt, use_cache=False, logits_to_keep=1)
            .logits[0, -1, self.codes]
            .float()
        )
        return logits, prompt.shape[1]

    def reply_prompt(self, row, thought, move):
        return (
            context(row)
            + f"\nYour tentative judgment: {thought}\nChosen move: {move}\nWrite one next tutor utterance."
        )

    def reply_loss(self, row, thought):
        prompt = self.prompt(self.reply_prompt(row, thought, row["move"]))
        target = self.tok.encode(row["reply"], add_special_tokens=False)[:95] + [
            self.tok.eos_token_id
        ]
        tokens = torch.tensor([target], device=self.device)
        ids = torch.cat([prompt, tokens], dim=1)
        logits = self.net(ids, use_cache=False, logits_to_keep=len(target) + 1).logits[
            :, :-1
        ]
        return F.cross_entropy(
            logits.float().reshape(len(target), -1), tokens.flatten()
        ), len(target)


def digest(net, adapter):
    result = hashlib.sha256()
    for name, p in net.named_parameters():
        if ("lora_" in name) == adapter:
            result.update(name.encode())
            for chunk in p.detach().reshape(-1).split(2**20):
                result.update(
                    chunk.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                )
    return result.hexdigest()


def execute(args, out):
    set_seed(args.seed)
    stage = args.stage
    if stage in ("A", "B", "C", "D", "eval") and not args.anchor:
        raise ValueError("specify the appropriate saved adapter")
    if stage == "sft" and args.anchor:
        raise ValueError("common SFT must start from the base")
    split = (
        "probe" if stage == "probe" else "dev" if stage in ("A", "eval") else "train"
    )
    path = args.data / (split + ".jsonl")
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf8"))
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != manifest["files"][split]["sha256"]
    ):
        raise ValueError("input manifest mismatch")
    rows = read_jsonl(path)[: args.limit]
    tutor = Tutor(args)
    net = tutor.net
    training = stage in ("sft", "B", "C", "D")
    if training:
        random.Random(args.seed).shuffle(rows)
    opt = (
        torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad], lr=args.lr, weight_decay=0
        )
        if training
        else None
    )
    teacher_before = digest(net, False)
    adapter_before = digest(net, True)
    save(
        out / "start.json",
        {
            "frozen": teacher_before,
            "adapter": adapter_before,
            "codes": tutor.codes,
            "ids": [r["id"] for r in rows],
            "data_sha256": manifest["files"][split]["sha256"],
        },
    )
    fixed = {r["id"]: tutor.judgment(r) for r in rows} if stage == "C" else {}
    steps = 0
    nonzero_grad_steps = 0
    with (out / "rows.jsonl").open("x", encoding="utf8") as log:
        for row in rows:
            thought, tail = fixed[row["id"]] if stage == "C" else tutor.judgment(row)
            gold = MOVES.index(row["move"])
            record = {
                "id": row["id"],
                "qid": row["qid"],
                "gold": row["move"],
                "thought": thought,
                "thought_ids": tail,
                "rollout_step": 0 if stage == "C" else steps,
            }
            with nullcontext() if training else torch.no_grad():
                teacher_mode = (
                    net.disable_adapter()
                    if stage == "probe" and args.anchor
                    else nullcontext()
                )
                with teacher_mode:
                    logits, length = tutor.action(row, thought)
                record.update(
                    action_context_tokens=length,
                    pred=MOVES[logits.argmax().item()],
                    probabilities=logits.detach().softmax(0).tolist(),
                )
                if stage == "probe":
                    with net.disable_adapter() if args.anchor else nullcontext():
                        for condition in ("correct", "wrong"):
                            target, _ = tutor.action(row, thought, condition)
                            record[condition] = target.softmax(0).tolist()
                elif training:
                    if stage in ("C", "D"):
                        with torch.no_grad(), net.disable_adapter():
                            target, _ = tutor.action(row, thought, "correct")
                            teacher = target.softmax(0)
                        record["teacher"] = teacher.tolist()
                        loss = F.kl_div(logits.log_softmax(0), teacher, reduction="sum")
                    else:
                        loss = -logits.log_softmax(0)[gold]
                    record["action_loss"] = loss.item()
                    if stage == "sft":
                        response_loss, n = tutor.reply_loss(row, thought)
                        record.update(reply_tokens=n, reply_loss=response_loss.item())
                        loss = loss + response_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(
                        [p for p in net.parameters() if p.requires_grad],
                        1.0,
                        error_if_nonfinite=True,
                    )
                    record["grad_norm"] = grad.item()
                    nonzero_grad_steps += int(grad.item() > 0)
                    opt.step()
                    steps += 1
                else:
                    record["reply"], record["reply_ids"] = tutor.generate(
                        tutor.reply_prompt(row, thought, record["pred"]), 80
                    )
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
    teacher_after = digest(net, False)
    adapter_after = digest(net, True)
    if teacher_after != teacher_before or (
        training and (adapter_after == adapter_before or not nonzero_grad_steps)
    ):
        raise RuntimeError("weight verification failed")
    if training:
        net.save_pretrained(out / "adapter")
    save(
        out / "status.json",
        {
            "status": "complete",
            "rows": len(rows),
            "steps": steps,
            "nonzero_grad_steps": nonzero_grad_steps,
            "frozen": teacher_after,
            "adapter": adapter_after,
            "semantic_calls": 0,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["probe", "sft", "A", "B", "C", "D", "eval"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--anchor")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "config.json", {k: str(v) for k, v in vars(args).items()})
    save(args.out / "status.json", {"status": "running"})
    try:
        execute(args, args.out)
    except BaseException:
        save(
            args.out / "status.json",
            {"status": "failed", "error": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
