"""Distil only the tutor's free-form content on a frozen classifier's predictions."""

import argparse
import json
import random
from pathlib import Path

import torch

from scripts.experiments.action_distillation.provenance import verified_base
from scripts.experiments.action_distillation.train import jsd
from scripts.experiments.diagnosis_probe import train_official_labels as baseline
from scripts.experiments.gold_evidence_first import data

STRATEGIES = dict(
    zip(
        ("Recall Failure", "Conceptual Gap", "Procedural Error", "Transfer Deficit"),
        (
            "Retrieval Practice",
            "Conceptual Explanation",
            "Stepwise Scaffolding",
            "Analogical Transfer",
        ),
        strict=True,
    )
)
SYSTEM = "你是小学数学导师。用简明中文直接对学生说话，根据学情和指定策略给一个可执行的下一步。只引用确实出现的历史，不猜测学生的具体解法，不直接给最终答案。"


def messages(current, prediction):
    label = prediction["prediction"]
    card = json.dumps(prediction["card"], ensure_ascii=False)
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"当前题\n{current}\n学情记录\n{card}\n预测诊断：{label}\n教学策略：{STRATEGIES[label]}\n请直接写教学反馈。",
        },
    ]


def ids(tokenizer, chat):
    text = tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(text, add_special_tokens=False)


def prepare(classifier, out):
    from scripts.experiments.diagnosis_probe.offline import SOURCE
    from scripts.experiments.study_cards.classifier_content import unpack

    out.mkdir(parents=True, exist_ok=False)
    report = json.loads((classifier / "report.json").read_text(encoding="utf8"))
    data.verify(SOURCE)
    for path in [
        SOURCE / data.MANIFEST,
        classifier / "classifier.joblib",
        classifier / "irt.joblib",
    ]:
        if data.digest(path) != report["hashes"][path.name]:
            raise ValueError("Changed classifier or source manifest")
    bank = Path("data/xes3g5m/official/XES3G5M/metadata/questions.json")
    solutions = json.loads(bank.read_text(encoding="utf8"))
    training = data.read_jsonl(SOURCE / "sft_memory_first.jsonl") + data.read_jsonl(
        SOURCE / "stage2.jsonl"
    )
    hashes = {}
    for role, rows, filename in [
        ("train", training, "train_oof.jsonl"),
        ("dev", data.read_jsonl(SOURCE / data.DEV_PROMPTS), "dev_predictions.jsonl"),
    ]:
        path = classifier / filename
        if data.digest(path) != report["hashes"][path.name]:
            raise ValueError("Classifier predictions changed")
        loaded = data.read_jsonl(path)
        cards = {r["sample_id"]: r for r in loaded}
        if (
            set(cards) != {r["sample_id"] for r in rows}
            or len(cards) != len(rows)
            or len(loaded) != len(cards)
        ):
            raise ValueError("Classifier and content split differ")
        records = []
        for r in rows:
            key = r["sample_id"]
            prediction = cards[key]
            if (role == "train") != isinstance(prediction["fold"], int):
                raise ValueError("Expected held-out predictions")
            current, _ = unpack(r)
            record = {
                "id": key,
                "prediction": prediction["prediction"],
                "public": messages(current, prediction),
            }
            if role == "train":
                reference = data.assistant_target(r)
                solution = solutions[data.group_metadata(r)["qid"]]["analysis"]
                if not solution.strip():
                    raise ValueError("Empty teacher solution")
                extra = "教学审核要点：用证据支持第一步，不要透露最后答案。"
                if solution:
                    extra += "\n仅供核验数学步骤的解析：" + solution[:1500]
                if prediction["prediction"] == reference["diagnosis"]:
                    extra += "\n同策略的一种训练参考反馈：" + reference["content"]
                record["private"] = extra
            records.append(record)
        data.write_rows(out / f"{role}.jsonl", records)
        hashes[role] = data.digest(out / f"{role}.jsonl")
    data.write_json(
        out / "manifest.json",
        {
            "hashes": hashes,
            "solutions_sha256": data.digest(bank),
            "classifier_report": data.digest(classifier / "report.json"),
            "classifier_weights": data.digest(classifier / "classifier.joblib"),
        },
    )


def logits(model, prompt, response):
    device = next(model.parameters()).device
    sequence = torch.tensor([prompt + response[:-1]], device=device)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        return model(
            input_ids=sequence, logits_to_keep=len(response), use_cache=False
        ).logits[0]


def divergence(student, target, method):
    if method == "jsd":
        return jsd(student, target)
    student_log = student.float().log_softmax(-1)
    teacher_log = target.detach().float().log_softmax(-1)
    if method == "forward_kl":
        p, q = teacher_log, student_log
    elif method == "reverse_kl":
        p, q = student_log, teacher_log
    else:
        raise ValueError("Unknown OPD method")
    return (p.exp() * (p - q)).sum(-1).mean()


def objective(model, public, teacher, response, method="jsd"):
    if not response or teacher == public:
        raise ValueError("Need sampled content and private teacher context")
    with torch.no_grad(), model.disable_adapter():
        target = logits(model, teacher, response)
    student = logits(model, public, response)
    return divergence(student, target, method)


def teacher_messages(row, privilege):
    text = row["private"]
    if privilege == "step_reference" and row["example"]:
        text += "\n同策略反馈示例：" + row["example"]
    chat = row["public"]
    return [
        chat[0],
        dict(chat[1], content=chat[1]["content"] + "\n训练私有材料\n" + text),
    ]


def train(args):
    from transformers import AutoTokenizer

    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak

    args.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.packet / "manifest.json").read_text(encoding="utf8"))
    if (
        args.privilege == "step_reference"
        and manifest.get("schema") != "router-content-v1"
    ):
        raise ValueError("Reference arm requires a reviewed router packet")
    if data.digest(args.packet / "train.jsonl") != manifest["hashes"]["train"]:
        raise ValueError("Training packet changed")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tiny = args.mode == "cpu-check"
    budget = 8 if tiny else 192
    if tiny:
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(42)
        torch.set_num_threads(2)
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=len(tok),
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
            )
        )
        model = get_peft_model(
            base,
            LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        provenance = {"base_revision": "random CPU Qwen2, seed 42"}
    else:
        provenance = verified_base(args.pin, args.model)
        model = baseline.new_student(args.model)
    reduce_mlp_peak(model, training_only=True)
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
    records = data.read_jsonl(args.packet / "train.jsonl")
    random.Random(42).shuffle(records)
    if manifest.get("schema") == "router-content-v1":
        # Exercise both teacher views in the same first batch in every arm.
        idx = next(i for i, row in enumerate(records) if row["example"])
        records[0], records[idx] = records[idx], records[0]
    if args.mode in {"pilot", "extended"}:
        selected = records[:4]
        represented = {r["private"] for r in selected if r["example"]}
        for row in records[4:]:
            if row["example"] and row["private"] not in represented:
                selected.append(row)
                represented.add(row["private"])
        chosen = {r["id"] for r in selected}
        selected.extend(
            r for r in records if r["id"] not in chosen and not r["example"]
        )
        pilot = selected[:24]
        if args.mode == "extended":
            ids_used = {r["id"] for r in pilot}
            records = (pilot + [r for r in records if r["id"] not in ids_used])[:96]
        else:
            records = pilot
    elif args.mode != "formal":
        records = records[:4]
    data.write_json(
        args.out / "config.json",
        {
            "ids": [r["id"] for r in records],
            "manifest": manifest,
            "revision": provenance["base_revision"],
            "seed": 42,
            "lr": 1e-5,
            "accum": 4,
            "budget": budget,
            "mode": args.mode,
            "example_rows": sum(bool(r.get("example")) for r in records),
            "method": args.method,
            "privilege": args.privilege,
        },
    )
    device = next(model.parameters()).device
    for offset in range(0, len(records), 4):
        batch = records[offset : offset + 4]
        opt.zero_grad()
        effective = 0
        for j, r in enumerate(batch):
            chat = r["public"]
            pub = ids(tok, chat)
            teacher = ids(tok, teacher_messages(r, args.privilege))
            if max(len(pub), len(teacher)) + budget > 32768:
                raise ValueError("Context budget exceeded")
            torch.manual_seed(42 + offset + j)
            x = torch.tensor([pub], device=device)
            model.eval()
            with (
                torch.no_grad(),
                torch.autocast(device.type, dtype=torch.bfloat16, enabled=not tiny),
            ):
                seq = model.generate(
                    x,
                    attention_mask=torch.ones_like(x),
                    max_new_tokens=budget,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tok.eos_token_id,
                    use_cache=True,
                )[0, len(pub) :].tolist()
            model.train()
            while seq and seq[-1] in tok.all_special_ids:
                seq.pop()
            label = {
                "id": r["id"],
                "prediction": r["prediction"],
                "response": tok.decode(seq),
                "tokens": seq,
                "public_tokens": len(pub),
                "teacher_tokens": len(teacher),
            }
            if seq and label["response"].strip():
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=not tiny
                ):
                    loss = objective(model, pub, teacher, seq, args.method)
                (loss / len(batch)).backward()
                effective += len(seq)
                label[args.method] = loss.item()
                if j == 0 or effective == len(seq):
                    anchor = teacher, seq
                    public_anchor = pub, seq
            with (args.out / "rollouts.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(label, ensure_ascii=False) + "\n")
        grad = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
        if not effective or grad <= 0:
            raise RuntimeError("No content gradient in batch")
        with torch.no_grad(), model.disable_adapter():
            teacher_before = logits(model, *anchor).detach().cpu()
        opt.step()
        with torch.no_grad(), model.disable_adapter():
            if not torch.equal(teacher_before, logits(model, *anchor).cpu()):
                raise ValueError("Fixed teacher changed")
        with (args.out / "steps.jsonl").open("a", encoding="utf8") as log:
            log.write(
                json.dumps(
                    {
                        "step": offset // 4 + 1,
                        "content_tokens": effective,
                        "grad": grad,
                        "teacher_equal": True,
                    }
                )
                + "\n"
            )
    updates = baseline.update_norms(model)
    if not any(v["frobenius"] for v in updates.values()):
        raise ValueError("No effective student update")
    model.save_pretrained(args.out / "adapter")
    model.eval()
    with torch.no_grad():
        original = logits(model, *public_anchor).cpu()
        model.load_adapter(args.out / "adapter", adapter_name="reloaded")
        model.set_adapter("reloaded")
        if not torch.equal(original, logits(model, *public_anchor).cpu()):
            raise ValueError("Reloaded adapter changed the student output")
    data.write_json(
        args.out / "receipt.json",
        {
            "steps": (len(records) + 3) // 4,
            "effective_update": updates,
            "reloaded_logits_equal": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="cmd", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("classifier", type=Path)
    prep.add_argument("out", type=Path)
    training = subs.add_parser("train")
    for key in ("packet", "model", "out"):
        training.add_argument("--" + key, required=True, type=Path)
    training.add_argument("--pin", type=Path)
    training.add_argument(
        "--method", choices=["jsd", "forward_kl", "reverse_kl"], default="jsd"
    )
    training.add_argument(
        "--privilege", choices=["step", "step_reference"], default="step"
    )
    training.add_argument(
        "--mode",
        choices=["short", "pilot", "extended", "formal", "cpu-check"],
        default="short",
    )
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.classifier, args.out)
    else:
        if args.mode != "cpu-check" and args.pin is None:
            parser.error("--pin is required for the pretrained model")
        train(args)
