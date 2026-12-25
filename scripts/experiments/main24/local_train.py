"""Translate the archived scheduler to the offline loader, preserving the actual trainer."""
from pathlib import Path

from . import OLD, R, START, TEACHER, read, rows, sha
from . import execute
from .verify import verify as verify_fit


def package(job,kind,smoke):
    if kind in ("feedback","local"):
        from .probe import verify as check_probe
        from .feedback import checked
        assert checked()["annotated"]==79
        assert any(check_probe(f)["forward"]==128 for f in sorted(R.glob("*probe_fit[0-9][0-9]"))
                   if (f/"verified.json").exists())
    if kind=="control":
        # A full historical replay is only warranted if the device changes the first batch.
        def diverges(f):
            first=read(f/"verified.json")
            return first["prior_public_identical"]<4 or any(
                not all(row.values()) for row in first["first_batch_vs_4090"])
        assert any(diverges(f) for f in R.glob("deskequal_smoke*") if (f/"verified.json").exists())
    if kind in ("equal","control","feedback","local","experience"):
        return execute.package(job,kind,smoke)
    from .fast import package as prepare
    return prepare(job,kind,smoke)


def verify(job):
    from .replay import check
    check(job)
    if read(job/"payload/bind.json").get("key") in ("equal","control","feedback","local","experience"):
        return verify_fit(job)
    from .fast import verify as check
    return check(job)


HEADER='''from pathlib import Path
import sys, json, time, torch, inspect, gc, boot
from peft import set_peft_model_state_dict
from boot import root,p as payload,out,net,tok,base,cfg,warm,tr,parent as teacher,sha
import learn

def fit_tiles(mlp):
    # The pinned fallback wraps the bound MLP in blocks of 80. Drop only that wrapper.
    fn=inspect.getclosurevars(mlp.forward).nonlocals["fn"]
    assert fn.__self__ is mlp and fn.__func__ is type(mlp).forward
    def apply(h):
        if h.shape[1]<=512:
            return fn(h)
        return torch.cat([fn(u) for u in h.split(512,dim=1)],dim=1)
    mlp.forward=apply

assert len(base.model.layers)==28
for layer in base.model.layers:
    fit_tiles(layer.mlp)
vram_before=torch.cuda.memory_allocated()
del boot.emb
gc.collect()
torch.cuda.empty_cache()
used=torch.cuda.memory_allocated()
print("training setup",used,vram_before,torch.cuda.mem_get_info(),flush=True)
(out/"training_device.json").write_text(json.dumps(dict(mlp=512,before=vram_before,used=used,
    checkpoint="non-reentrant",cache=False,placement="frozen lookup only",free=torch.cuda.mem_get_info())))

def read(k):
    file=(Path(k+".jsonl") if k.startswith("result/") else payload/(k+".jsonl"))
    return [json.loads(line) for line in file.read_text("utf8").splitlines()]

student=root/"outputs/pa_opsd/grounded_opd_bupt_20261215_r1/uniform/adapter"
assert warm.validate(teacher)==cfg["teacher"] and torch.cuda.is_bf16_supported()
assert sha(student/"adapter_model.safetensors")==cfg["start"]!=cfg["teacher"]
assert sha(student/"adapter_config.json")==cfg["config"]
assert base.is_gradient_checkpointing and not base.config.use_cache
assert torch.are_deterministic_algorithms_enabled()
assert all(m.p==0 for m in net.modules() if isinstance(m,torch.nn.Dropout))
warm.audit(net,teacher,initial=True)
'''
BOOT='''import boot
import runpy,sys
from pathlib import Path
sys.path.append(str(Path("payload").resolve()))
runpy.run_path("payload/deterministic.py",run_name="__main__")
'''
SAVE='''    if not smoke and (i+4)%32==0:
        from safetensors.torch import save_file
        d=Path("recovery")/str(i//4+1)
        d.mkdir(parents=True)
        # The optimizer is archived as tensors only. No pickle and no implicit resumption.
        state={}
        for name,z in net.named_parameters():
            if z.requires_grad:
                state[name]=z.detach().cpu().contiguous()
                for subkey,v in opt.state[z].items():
                    state[name+"."+subkey]=v.detach().cpu().contiguous()
        assert len(state)==4*392
        save_file(state,d/"student_optimizer.safetensors")
        del state
        (d/"status.json").write_text(json.dumps(dict(steps=i//4+1,
            student_optimizer=sha(d/"student_optimizer.safetensors"),
            bind=sha(Path("bind.json")),rollouts=sha(out/"rollouts.jsonl"),batches=sha(out/"steps.jsonl"))))
        print("saved",i+4,torch.cuda.mem_get_info(),flush=True)
'''


def scripts(job,kind):
    from .replay import augment
    if kind not in ("equal","feedback","local","control","experience"):
        from .fast import scripts as build
        cfg,files=build(job,kind)
        return cfg,augment(job,files)
    b=execute.validate_inputs(job)
    assert b["key"]==kind and b["start"]==START and b["teacher"]==TEACHER
    orig=(job/"payload/gpu.py").read_text("utf8")
    assert sha(job/"payload/gpu.py")==sha(OLD/"payload/gpu.py")
    anchor="initial=warm.weights(student)"
    assert orig.count(anchor)==1 and orig.count("\nnorms=audit(False)")==1
    gpu=HEADER+orig[orig.index(anchor):].replace("\nnorms=audit(False)","\n"+SAVE+"norms=audit(False)")
    assert 'learn.step(net,tok,fit[i:i+4],"uniform",opt,params,out,i//4+1)' in gpu
    if job.name.startswith("masktrace"):
        from .maskcheck import instrument
        return b, instrument(job,b,{"main.py":BOOT,"gpu.py":gpu})
    return b, augment(job, {"main.py":BOOT, "gpu.py":gpu})
