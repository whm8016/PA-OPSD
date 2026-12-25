"""Guard the optional local CUDA replay path. Suffixes 61..69 are for this variant."""
from . import HERE, R, dump, read, rows, sha


def requested(job):
    return job.name.startswith("desk") and job.name[-2:].isdigit() and 61 <= int(job.name[-2:]) <= 69


def augment(job, files):
    if requested(job):
        files = dict(files)
        files["replay_gpu.py"] = (HERE/"replay_gpu.py").read_text("utf8")
        entry = "gpu.py" if "gpu.py" in files else "main.py"
        before = "initial=warm.weights(student)" if entry=="gpu.py" else 'runpy.run_path("payload/fast_gpu.py"'
        assert files[entry].count(before) == 1
        instruction = "import replay_gpu as replay\nreplay.enable(boot.net,boot.base,boot.out)\n"
        if job.name.endswith("62"):
            files["lean_gpu.py"]=(HERE/"lean_gpu.py").read_text("utf8")
            instruction+="import lean_gpu as lean\nlean.install(boot.net,boot.base,boot.out)\n"
            if entry=="gpu.py":
                hook="opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)"
                assert files[entry].count(hook)==1
                files[entry]=files[entry].replace(hook, hook+"\nlean.attach(opt,out)")
        files[entry] = files[entry].replace(before, instruction + before)
    return files


def expect(outputs, key, active, sample):
    assert len(outputs)%4 == 0
    return [dict(active=active, sample=sample, inference=not sample,
                 replayed=max(len(v[key]) for v in outputs[i:i+4])-1)
            for i in range(0,len(outputs),4)]


def expected(job, cfg):
    out = job/"result"
    if cfg["key"] == "fast":
        # Each partial batch goes through the native generation path. The technical
        # batch contains both triggered and non-triggered cases and never pads them.
        x = rows(out/"generated.jsonl")
        expected = []
        for i in range(0, len(x)):
            if i and (x[i]["active"],x[i]["arm"]) == (x[i-1]["active"],x[i-1]["arm"]):
                continue
            end = i
            while end<len(x) and (x[end]["active"],x[end]["arm"]) == (x[i]["active"],x[i]["arm"]):
                end+=1
            full = i+4*((end-i)//4)
            expected += expect(x[i:full],"tokens","default",False)
        return expected
    before = [] if not cfg["smoke"] else expect(rows(out/"before.jsonl"),"tokens","default",False)
    return before + expect(rows(out/"rollouts.jsonl"),"tokens","default",True) + \
        expect(rows(out/"responses.jsonl"),"tokens","test",False)


def compare(short, eager, same_arm):
    assert read(eager/"verified.json")["steps"]==1
    x,y=short/"result",eager/"result"
    assert rows(x/"before.jsonl")==rows(y/"before.jsonl")
    for i,j in zip(rows(x/"rollouts.jsonl"),rows(y/"rollouts.jsonl"),strict=True):
        for k in ("prompt","tokens","gold","ce_gradient","ce"):
            assert i[k]==j[k], k
    if same_arm:
        for name in ["rollouts.jsonl","steps.jsonl","step1.json","responses.jsonl"]:
            assert sha(x/name)==sha(y/name),name
        assert read(x/"done.json")["norms"]==read(y/"done.json")["norms"]
    return dict(job=eager.name, receipt=sha(eager/"verified.json"), same_arm=same_arm)


def check(job):
    if not requested(job):
        return
    b=read(job/"bind.json")
    assert sha(job/"replay_gpu.py")==b["local_code"]["replay_gpu.py"]
    path=job/"result/replay.jsonl"
    got=rows(path) if path.exists() else []
    want=expected(job,b)
    for x,y in zip(got,want,strict=True):
        assert {k:x[k] for k in y}==y
        assert 0<=x["replayed"]<192 and x["batch"]==4 and 0<x["wall"]<float("inf")
        assert x["exact"]==(140 if x["replayed"] else 0)
    eager=None
    if b["train"] and b["smoke"]:
        eager=compare(job,R/"deskequal_smoke52",b["key"]=="equal")
    if job.name.endswith("62"):
        states=rows(job/"result/residency.jsonl")
        phases=[v["phase"] for v in states]
        assert phases[0]=="load" and phases.count("start")==phases.count("decode")==phases.count("prefill")
        assert phases.count("adam")==((1 if b["smoke"] else 32) if b["train"] else 0)
        if b["train"]:
            assert phases.count("decode")==len(got)
    meta=dict(seq=len(got), projections=sum(x["exact"] for x in got),
              one_token=sum(x["replayed"] for x in got),seconds=sum(x["wall"] for x in got),
              eager=eager, bind=sha(job/"bind.json"), returned=sha(job/"returned.json"))
    f=job/"replay_check.json"
    if not f.exists():
        dump(f,meta)
    assert read(f)==meta
    return meta
