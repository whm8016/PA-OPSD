"""PA-OPSD with a fixed round-start policy as teacher."""

import argparse
import hashlib
import json
import math
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment

if __package__:
    from . import train as core
else:
    import train as core


UPSTREAM_OPSD_COMMIT = "ae7d2519e94920c4eb6206c0c26de46d9c50abae"


def load_fixed_teacher(model, checkpoint):
    # The initial policy here includes the existing SFT LoRA. Keep a frozen copy
    # of it on the shared frozen base instead of disabling it as in base-start OPSD.
    model.load_adapter(checkpoint, adapter_name="fixed_teacher", is_trainable=False)
    model.set_adapter("default")
    if any(
        p.requires_grad and "default" not in name.split(".")
        for name, p in model.named_parameters()
    ):
        raise ValueError(
            "Fixed teacher requires all trainable weights to belong to the student adapter"
        )


@contextmanager
def fixed_teacher_forward(model):
    with torch.no_grad():
        try:
            model.set_adapter("fixed_teacher")
            # PEFT set_adapter makes the active adapter trainable automatically.
            model.requires_grad_(False)
            yield
        finally:
            model.set_adapter("default")


@contextmanager
def base_teacher_forward(model):
    with torch.no_grad(), model.disable_adapter():
        yield


def fresh_lora_hash(model):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save

    state = get_peft_model_state_dict(model)
    tensors = {key: state[key].detach().cpu().contiguous() for key in sorted(state)}
    return hashlib.sha256(save(tensors)).hexdigest()


def action_kl(student, teacher):
    target = teacher.detach().float().log_softmax(-1)
    return (target.exp() * (target - student.float().log_softmax(-1))).sum(-1).mean()


def team_extra(row, team):
    # Standard solution and hypotheses are privileged. The team only saw this same problem.
    fields = [
        ("审核意见", team["verifier"][:450]),
        ("诊断者", team["diagnoser"][:200]),
        ("策略教师", team["pedagogue"][:200]),
        ("量规", row["rubric"]),
        ("标准解", row["solution"][:700]),
    ]
    if row["misconception"]:
        fields.insert(1, ("待核对误概念", row["misconception"]))
    return "\n".join(k + "：" + v for k, v in fields)


def teacher_ids(tok, row, text, neutral=False):
    marker = "\n教师私有资料："
    prompt = tok.apply_chat_template(
        [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["public"] + marker},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    head, tail = prompt.rsplit(marker, 1)
    ids = tok.encode(text, add_special_tokens=False)[:768]
    if neutral:
        filler = tok.encode("档案依次装入灰色文件夹。", add_special_tokens=False)
        ids = (filler * (len(ids) // len(filler) + 1))[: len(ids)]
    return (
        tok.encode(head + marker, add_special_tokens=False)
        + ids
        + tok.encode(tail, add_special_tokens=False)
    )


def parse_team(text):
    try:
        value = json.JSONDecoder().raw_decode(text[text.index("{") :])[0]
        if (
            value["diagnosis"] in list("RCPT")
            and value["action"] in list("ABCDEFGH")
            and isinstance(value["first_move"], str)
            and value["first_move"].strip()
        ):
            return value
    except (ValueError, KeyError, TypeError):
        pass
    return None


def dialogue(model, tok, prompt, row, limit, teacher_text=None, stochastic=True):
    seq, decisions = [], []
    for lb, choices, field in [
        ("证据=", "0123"[: len(row["evidence_positions"]) + 1], None),
        ("\n诊断=", "RCPT", "diagnosis"),
        ("\n动作=", "ABCDEFGH", "action"),
    ]:
        seq.extend(tok.encode(lb, add_special_tokens=False))
        ids = core.codes(tok, choices)
        if teacher_text and field:
            choice = choices.index(teacher_text[field])
        else:
            with torch.no_grad():
                logits = (
                    model(core.tensor(prompt + seq), logits_to_keep=1, use_cache=False)
                    .logits[0, -1, ids]
                    .float()
                )
                choice = (
                    int(torch.multinomial((logits / 0.7).softmax(0), 1))
                    if stochastic
                    else int(logits.argmax())
                )
        decisions.append((len(seq), ids, choices[choice]))
        seq.append(ids[choice])
    seq.extend(tok.encode("\n给学生的话=", add_special_tokens=False))
    offset = len(seq)
    if teacher_text:
        words = tok.encode(teacher_text["first_move"], add_special_tokens=False)[:limit]
    else:
        x = core.tensor(prompt + seq)
        with torch.no_grad():
            params = {
                "do_sample": stochastic,
                "max_new_tokens": limit,
                "use_cache": True,
                "pad_token_id": tok.eos_token_id,
            }
            if stochastic:
                params.update(temperature=0.7, top_p=0.9)
            gen = model.generate(
                input_ids=x, attention_mask=torch.ones_like(x), **params
            )
        words = gen[0, len(prompt) + len(seq) :].tolist()
    if not words:
        raise ValueError("Missing teaching text")
    return seq + words, decisions, offset


def gold_diagnosis_ce(student, diagnosis_decision, gold_label):
    pos, ids, _ = diagnosis_decision
    logits = student[pos, ids].float()
    target = logits.new_tensor(core.LABELS.index(gold_label), dtype=torch.long)
    return torch.nn.functional.cross_entropy(logits, target)


def load_soft_targets(path, cfg):
    if core.sha(path) != cfg["sha256"]["soft_targets"]:
        raise ValueError("Soft target file changed")
    records = core.read(path)
    if [r["id"] for r in records] != cfg["train_ids"]:
        raise ValueError("Soft targets do not match the ordered training IDs")
    targets = {}
    for r in records:
        p = r["probabilities"]
        if set(p) != set(core.LABELS):
            raise ValueError("Soft targets must name all four classes")
        values = [p[label] for label in core.LABELS]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or not math.isclose(sum(values), 1, abs_tol=1e-6):
            raise ValueError("Invalid classifier probability distribution")
        targets[r["id"]] = values
    return targets


def losses(s, t, seq, decisions, content):
    pos, ids, _ = decisions[-1]
    act = action_kl(s[pos, ids], t[pos, ids])
    token = core.jsd(s[content:], t[content:])
    # Canonical public scaffold is known, without any teacher label or preferred action.
    decision_positions = {entry[0] for entry in decisions}
    scaffold = [j for j in range(content) if j not in decision_positions]
    anchor = torch.nn.functional.cross_entropy(
        s[scaffold].float(), core.tensor(seq)[0, scaffold]
    )
    return act, token, anchor


def teacher_draft_ids(bundle, cfg, rows):
    path = bundle / "assignment.json"
    if core.sha(path) != cfg["sha256"]["assignment"]:
        raise ValueError("Changed rollout assignment")
    plan = json.loads(path.read_text(encoding="utf-8"))
    panel = plan["rows"]
    if ([item["id"] for item in panel] != cfg["train_ids"]
            or plan["seed"] != cfg["seed"] or plan["material"] != "records"):
        raise ValueError("Rollout assignment differs from the training protocol")
    counts = {(label, role): 0 for label in core.LABELS for role in ("student", "teacher")}
    for item in panel:
        group = (rows[item["id"]]["gold"], item["draft_by"])
        if group not in counts or item["gold"] != group[0]:
            raise ValueError("Invalid rollout assignment label or role")
        counts[group] += 1
    if set(counts.values()) != {9} or len({r["id"] for r in panel}) != 72:
        raise ValueError("Expected nine distinct cases per label and role")
    return {item["id"] for item in panel if item["draft_by"] == "teacher"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "model", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    start_policy = p.add_mutually_exclusive_group(required=True)
    start_policy.add_argument("--adapter", type=Path)
    start_policy.add_argument("--start-from-base", action="store_true")
    p.add_argument(
        "--arm",
        choices=[
            "pa",
            "pa_mixed",
            "pa_gold_diag",
            "pa_gold_soft_diag",
            "action_kl",
            "content",
            "teacher_sft",
            "wrong",
            "neutral",
            "solution_only",
            "no_eedi",
        ],
        required=True,
    )
    p.add_argument(
        "--teacher-mode",
        choices=("fixed",),
        default="fixed",
        help="Freeze the initial Gold SFT policy",
    )
    p.add_argument("--count", type=int, default=72)
    p.add_argument(
        "--material",
        choices=("solution", "statistics", "records"),
        help="Use a frozen history-comparison input with the joint PA objective",
    )
    p.add_argument("--limit", type=int, default=72)
    a = p.parse_args()
    if a.material and a.arm not in ("pa", "pa_mixed", "pa_gold_diag", "pa_gold_soft_diag"):
        p.error("--material requires a joint PA objective")
    if a.arm == "pa_mixed" and (not a.start_from_base or a.material != "records"):
        p.error("pa_mixed requires --start-from-base --material records")
    if a.start_from_base and not a.material:
        p.error("--start-from-base requires a history comparison --material")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    text_sft = a.arm == "teacher_sft"
    cfg = json.loads((a.bundle / "protocol.json").read_text())
    assert core.sha(a.bundle / "train.jsonl") == cfg["sha256"]["train"]
    if a.start_from_base != (cfg.get("student_start") == "base"):
        raise ValueError("Requested start does not match the frozen protocol")
    initial_adapter = None if a.start_from_base else core.GOLD_SHA
    base_pin = None
    if a.start_from_base:
        if __package__:
            from . import provenance
        else:
            import provenance
        provenance.verified_base(a.bundle, a.model)
        base_pin = core.sha(a.bundle / "base_verification.json")
    elif core.sha(a.adapter / "adapter_model.safetensors") != initial_adapter:
        raise ValueError("Wrong starting adapter")
    rows = {r["id"]: r for r in core.read(a.bundle / "train.jsonl")}
    keys = cfg["train_ids"][: a.count]
    teacher_drafts = teacher_draft_ids(a.bundle, cfg, rows) if a.arm == "pa_mixed" else set()
    team_file = None
    team = {}
    comparison = {}
    material_hash = None
    if a.material:
        material_path = a.bundle / "materials.jsonl"
        material_hash = core.sha(material_path)
        if material_hash != cfg["sha256"]["materials"]:
            raise ValueError("Changed teacher materials")
        material_rows = core.read(material_path)
        if [r["id"] for r in material_rows] != cfg["train_ids"]:
            raise ValueError("Misaligned teacher materials")
        comparison = {r["id"]: r[a.material] for r in material_rows}
    else:
        mapped = json.loads((a.bundle / "eedi_candidates.json").read_text())
        for row in rows.values():
            row["misconception"] = mapped.get(row["id"], {}).get("candidate", "")
        team_file = (
            a.bundle
            / "team"
            / ("verifier_no_eedi.jsonl" if a.arm == "no_eedi" else "verifier.jsonl")
        )
        team = {r["id"]: r for r in core.read(team_file) if r["split"] == "train"}
    if (
        len(keys) != a.count
        or len(set(keys)) != len(keys)
        or not set(keys) <= rows.keys()
        or not set(keys) <= (comparison if a.material else team).keys()
    ):
        raise ValueError("Unverified team records or sample count")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    with_gold = a.arm in ("pa_gold_diag", "pa_gold_soft_diag")
    soft = load_soft_targets(a.bundle / "soft_targets.jsonl", cfg) if a.arm == "pa_gold_soft_diag" else {}
    if with_gold:
        for key in keys:
            if rows[key].get("gold") not in core.LABELS:
                raise ValueError(f"Missing or invalid Gold diagnosis for {key}")
    text = comparison if a.material else {k: team_extra(rows[k], team[k]) for k in keys}
    donors = {}
    if a.arm == "wrong":
        lengths = [
            len(tok.encode(text[k], add_special_tokens=False)[:768]) for k in keys
        ]
        cost = [
            [
                abs(lengths[i] - lengths[j])
                if rows[k]["qid"] != rows[l]["qid"]
                and rows[k]["solution"] != rows[l]["solution"]
                else 1000000
                for j, l in enumerate(keys)
            ]
            for i, k in enumerate(keys)
        ]
        ii, jj = linear_sum_assignment(cost)
        assert all(cost[i][j] < 1000000 for i, j in zip(ii, jj, strict=True))
        donors = {keys[i]: keys[j] for i, j in zip(ii, jj, strict=True)}
    a.out.mkdir(exist_ok=False)
    base = AutoModelForCausalLM.from_pretrained(
        a.model,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda"},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    initial_lora = None
    if a.start_from_base:
        torch.manual_seed(cfg["seed"])
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
            ),
        )
        updates = [
            p for name, p in model.named_parameters() if ".lora_B.default." in name
        ]
        if not updates or any(torch.count_nonzero(p).item() for p in updates):
            raise ValueError("Fresh LoRA must leave the initial base policy unchanged")
        initial_lora = fresh_lora_hash(model)
        teacher_forward = base_teacher_forward
    else:
        model = PeftModel.from_pretrained(base, a.adapter, is_trainable=True)
        load_fixed_teacher(model, a.adapter)
        teacher_forward = fixed_teacher_forward
    model.eval()
    opt = torch.optim.AdamW(
        [v for v in model.parameters() if v.requires_grad], lr=1e-5, weight_decay=0
    )
    start = time.monotonic()
    with (a.out / "steps.jsonl").open("x", encoding="utf-8") as log:
        for i, key in enumerate(keys):
            torch.manual_seed(cfg["seed"] + i)
            row = rows[key]
            public = core.context(tok, row, "public")
            z = text[donors[key] if a.arm == "wrong" else key]
            if a.arm == "solution_only":
                z = row["solution"]
            if a.arm == "no_eedi":
                z = team_extra(dict(row, misconception=""), team[key])
            if a.material:
                z = comparison[key]
                if len(tok.encode(z, add_special_tokens=False)) > 768:
                    raise ValueError("Teacher material would be truncated")
            teacher = teacher_ids(tok, row, z, a.arm == "neutral")
            parsed = parse_team(team[key]["verifier"]) if text_sft else None
            drafted_by_teacher = text_sft or key in teacher_drafts
            rollout_context = teacher_forward(model) if drafted_by_teacher else nullcontext()
            with rollout_context:
                seq, decs, off = dialogue(
                    model,
                    tok,
                    teacher if drafted_by_teacher else public,
                    row,
                    a.limit,
                    parsed,
                    not text_sft,
                )
            if not text_sft:
                with teacher_forward(model):
                    target = core.aligned(model, teacher, seq)
            s = core.aligned(model, public, seq)
            details = {}
            if text_sft:
                loss = torch.nn.functional.cross_entropy(s.float(), core.tensor(seq)[0])
            else:
                act, word, anchor = losses(s, target, seq, decs, off)
                if a.arm == "action_kl":
                    loss = act + 0.05 * anchor
                elif a.arm == "content":
                    loss = word + 0.05 * anchor
                elif a.arm == "solution_only":
                    loss = word
                else:
                    loss = 0.5 * act + 0.5 * word + 0.05 * anchor
                details = {
                    "action_kl": act.item(),
                    "content_jsd": word.item(),
                    "format_ce": anchor.item(),
                }
                if with_gold:
                    diag = gold_diagnosis_ce(s, decs[1], row["gold"])
                    loss = loss + diag
                    details.update(diagnosis_ce=diag.item(), gold_label=row["gold"],
                                   diagnosis_position=decs[1][0])
                if soft:
                    pos, ids, _ = decs[1]
                    logp = s[pos, ids].float().log_softmax(-1)
                    target_probs = logp.new_tensor(soft[key])
                    soft_kl = torch.nn.functional.kl_div(logp, target_probs, reduction="sum")
                    loss = loss + soft_kl
                    details["diagnosis_soft_kl"] = soft_kl.item()
            accumulation = min(2, len(keys) - (i // 2) * 2)
            (loss / accumulation).backward()
            grad = None
            if i % 2 or i + 1 == len(keys):
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1))
                if not torch.isfinite(torch.tensor(grad)):
                    raise ValueError("Nonfinite gradient")
                opt.step()
                opt.zero_grad(set_to_none=True)
            record = dict(
                id=key,
                arm=a.arm,
                loss=loss.item(),
                grad_norm=grad,
                public_tokens=len(public),
                teacher_tokens=len(teacher),
                evidence=decs[0][2],
                diagnosis=decs[1][2],
                action=decs[2][2],
                action_position=decs[2][0],
                content_start=off,
                output_tokens=seq,
                first_move=tok.decode(seq[off:], skip_special_tokens=True),
                capped=len(seq) - off == a.limit and seq[-1] != tok.eos_token_id,
                source=("team_text" if parsed else "fixed_teacher_rollout")
                if drafted_by_teacher
                else "on_policy_sample",
                donor=donors[key] if a.arm == "wrong" else None,
                **details,
            )
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
    model.save_pretrained(a.out / "adapter", selected_adapters=["default"])
    h = core.sha(a.out / "adapter/adapter_model.safetensors")
    if h == core.GOLD_SHA or (initial_lora and fresh_lora_hash(model) == initial_lora):
        raise ValueError("Expected updated student LoRA")
    (a.out / "receipt.json").write_text(
        json.dumps(
            {
                "arm": a.arm,
                "examples": len(keys),
                "updates": (len(keys) + 1) // 2,
                "teacher_mode": a.teacher_mode,
                "material": a.material,
                "materials_sha256": material_hash,
                **({"assignment_sha256": cfg["sha256"]["assignment"],
                    "teacher_drafts": len(teacher_drafts.intersection(keys)),
                    "student_drafts": len(keys) - len(teacher_drafts.intersection(keys))}
                   if a.arm == "pa_mixed" else {}),
                **({"soft_targets_sha256": cfg["sha256"]["soft_targets"], "soft_kl_weight": 1.0} if soft else {}),
                "student_start": "base" if a.start_from_base else "gold_sft",
                "teacher_policy": "base" if a.start_from_base else "gold_sft",
                "teacher_snapshot_adapter_sha256": initial_adapter,
                "base_verification_sha256": base_pin,
                "fresh_lora_sha256": initial_lora,
                "upstream_opsd_reference": UPSTREAM_OPSD_COMMIT,
                "initial": initial_adapter,
                "final": h,
                "seconds": time.monotonic() - start,
                "code": core.sha(Path(__file__)),
                "shared": core.sha(Path(core.__file__)),
                "team": core.sha(team_file) if team_file else None,
                "limit": a.limit,
                "input_hash": cfg["sha256"]["train"],
                "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
            }
        )
    )


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["diagnosis-privilege"]:
        from scripts.experiments.opd_evolver.diagnosis_privilege import (
            main as privilege_main,
        )
        privilege_main(sys.argv[2:])
    elif sys.argv[1:2] == ["slow-diagnosis"]:
        from scripts.experiments.opd_evolver.slow_cycle import main as slow_main
        slow_main(sys.argv[2:])
    elif sys.argv[1:2] == ["equation-review"]:
        if __package__:
            from ..opd_evolution_research.equation_review import train_equation
        else:
            import train_equation
        train_equation.main(sys.argv[2:], sys.modules[__name__])
    elif sys.argv[1:2] == ["step-state"]:
        if __package__:
            from ..study_cards.step_state import train_policy
        else:
            import train_policy
        train_policy.main(sys.argv[2:], sys.modules[__name__])
    else:
        main()
