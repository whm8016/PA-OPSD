"""Verify the patched loss, the fixed speaker inputs and the returned training artifacts."""
import ast
import hashlib
import math
import tarfile

from .prepare import BRIDGE, OLD, OLD_JOINT, OLD_SFT, RUN, read, rows, sha, write


def check_loss(path):
    import torch

    with tarfile.open(path) as package:
        src = ast.parse(package.extractfile(BRIDGE).read().decode())
    fn = next(item for item in src.body if isinstance(item, ast.FunctionDef) and item.name == "loss_fn")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), BRIDGE, "exec"), scope)
    gen = torch.Generator().manual_seed(42)
    for count in (1, 8, 9, 192):
        student = torch.randn(count, 7, generator=gen, requires_grad=True)
        teacher = torch.randn(count, 7, generator=gen, requires_grad=True)
        loss = scope["loss_fn"](student, teacher, "forward")
        expected = torch.nn.functional.kl_div(student.log_softmax(-1), teacher.detach().softmax(-1), reduction="batchmean")
        torch.testing.assert_close(loss, expected)
        d_student, d_teacher = torch.autograd.grad(loss, (student, teacher), allow_unused=True)
        torch.testing.assert_close(d_student, (student.softmax(-1) - teacher.detach().softmax(-1))/count)
        assert d_teacher is None


def verify(job, mode):
    import torch
    from safetensors.torch import load_file

    result = job / "result"
    archive = read(job / "returned.json")
    assert archive["exit"] == 0
    assert all(sha(job / member) == expected for member, expected in archive["files"].items())
    history = read(OLD / "uniform/config.json")
    plan = read(RUN / "plan.json")
    receipt, config = [read(result / name) for name in ("receipt.json", "config.json")]
    count, ndev = (4, 4) if mode == "smoke" else (420, 140)
    effective = {**history, "weights":[1,1], "mode":mode,
                 "ids":history["ids"][:count], "dev":history["dev"][:ndev]}
    assert config.keys() == effective.keys()
    for key,value in effective.items():
        if key in ("entry","code"):
            continue
        assert config[key] == value, key
    assert config["entry"] == plan["file_sha"]["scripts/experiments/study_cards/grounded_opd/run.py"]
    assert config["code"] == {**history["code"], "bridge_opd.py":plan["file_sha"][BRIDGE]}
    trajectory = rows(result / "rollouts.jsonl")
    steps = rows(result / "steps.jsonl")
    assert [item["id"] for item in trajectory] == config["ids"]
    assert len(steps) == count//4 == receipt["updates"] and receipt["reload"]
    assert all(step["updated"] and step["base_equal"] and step["active_groups"] == 4
               and math.isfinite(step["grad"]) and step["grad"]>0 and step["logit_delta"]>0 for step in steps)
    assert all(math.isclose(x["weight"],0.5,rel_tol=0,abs_tol=6e-8) and len(x["tokens"])==len(x["kl_gradient"])
               and len(x["gold"])==len(x["ce_gradient"]) and max(x["kl_gradient"])>0 and max(x["ce_gradient"])>0
               and all(math.isfinite(y) for y in x["kl_gradient"]+x["ce_gradient"]) for x in trajectory)
    prompt_key = lambda row: (row["id"],row["prediction"],row["prompt"])
    answers = rows(result / "generate/responses.jsonl")
    assert len(answers) == ndev == receipt["responses"]
    for old in (OLD_JOINT, OLD_SFT):
        assert [prompt_key(x) for x in answers] == [prompt_key(x) for x in rows(old)[:ndev]]
    assert all(len(x["tokens"])<=192 for x in answers)
    old_adapter = OLD.parent / "matched420_bupt_20261215_r1/sft420/adapter/adapter_model.safetensors"
    new_adapter = result / "adapter/adapter_model.safetensors"
    assert sha(old_adapter) == plan["parent"]
    old, new = load_file(str(old_adapter)), load_file(str(new_adapter))
    assert old.keys() == new.keys()
    deltas = {k: torch.linalg.vector_norm(new[k].float()-v.float()).item() for k,v in old.items()}
    assert all(math.isfinite(x) for x in deltas.values()) and sum(deltas.values())>0
    out = dict(mode=mode, train=count, dev=ndev, updates=len(steps), weight=[1,1],
               min_grad=min(step["grad"] for step in steps), changed_tensors=sum(x>0 for x in deltas.values()),
               adapter_l2=math.sqrt(sum(x*x for x in deltas.values())),
               changed_modules=sum(x["frobenius"]>0 for x in receipt["norms"].values()),
               teacher_logits_fixed_every_step=True, parent=sha(old_adapter), adapter=sha(new_adapter),
               ce_positions=sum(len(x["ce_gradient"]) for x in trajectory),
               kl_positions=sum(len(x["kl_gradient"]) for x in trajectory),
               deployment="140 exact matched prompts" if mode=="formal" else "4 exact matched prompts",
               empty=sum(not x["content"].strip() for x in answers),
               sha=sha(result / "generate/responses.jsonl"))
    if not (job/"verified.json").exists():
        write(job/"verified.json",out)
    assert read(job/"verified.json")==out
    print(out)
    return out
