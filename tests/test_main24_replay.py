import math

import pytest
import torch

from scripts.experiments.main24 import OLD, R, execute, lines, local_train, replay, rows
from scripts.experiments.main24.learn import check_logits_grad, forward_kl, validate_coefficient


def test_archived_weight_and_precision_guard():
    src=rows(OLD/"result/rollouts.jsonl")
    assert sum(x["weight"]!=0.5 for x in src)==20
    assert len(src[1]["gold"])==164 and src[1]["weight"]==0.5000000298023224
    for x in src:
        validate_coefficient(x["weight"])
    for value in [math.nan,math.inf,0,1,0.5000001,0.4999999]:
        with pytest.raises(AssertionError):
            validate_coefficient(value)
    x=torch.randn(164,27,requires_grad=True)
    t=torch.randn_like(x)
    w=src[1]["weight"]
    (forward_kl(x,t)*(w/4)).backward()
    assert check_logits_grad(x,4,0,len(t),teacher=t,weight=w)<1e-5
    with pytest.raises(AssertionError):
        check_logits_grad(x,4,0,len(t),teacher=t,weight=.4999)


def test_optional_stage(tmp_path):
    pairs=[]
    for suffix in ["52","61"]:
        job=tmp_path/("deskequal_smoke"+suffix)
        execute.package(job,"equal",True)
        cfg,files=local_train.scripts(job,"equal")
        pairs.append((cfg,files))
        assert ("replay_gpu.py" in files)==(suffix=="61")
        assert ("replay.enable(" in files["gpu.py"])==(suffix=="61")
        for name,code in files.items():
            compile(code,name,"exec")
    assert pairs[0][0]==pairs[1][0]
    assert pairs[0][1]["main.py"]==pairs[1][1]["main.py"]
    assert not replay.requested(R/"equal_fit61")
    mock={"main.py":'import boot,runpy\nrunpy.run_path("payload/fast_gpu.py",run_name="__main__")\n'}
    src=replay.augment(R/"deskfast_fit61",mock)
    compile(src["main.py"],"fast.py","exec")
    assert "enable" in src["main.py"] and "enable" not in mock["main.py"]


def test_verify_decode_lengths(tmp_path):
    dest=tmp_path/"result"
    dest.mkdir()
    samples=[dict(tokens=[1]*n) for n in [7,6,19,9]]
    for k in ["before","responses","rollouts"]:
        lines(dest/(k+".jsonl"),samples)
    v=replay.expected(tmp_path,dict(key="control",smoke=True))
    assert len(v)==3 and all(z["replayed"]==18 for z in v)
    assert [z["sample"] for z in v]==[False,True,False]
    assert [z["active"] for z in v]==["default","default","test"]
    typical=[]
    for active,n in [(True,87),(False,41)]:
        for i in range(0,n,4):
            for arm in (["public","general","lesson"] if active else ["public"]):
                typical += [dict(active=active,arm=arm,tokens=[1]*5) for j in range(min(n-i,4))]
    lines(dest/"generated.jsonl",typical)
    e=replay.expected(tmp_path,dict(key="fast",smoke=False))
    assert len(e)==73 and all(z["replayed"]==4 for z in e)


def test_optimizer_chain(tmp_path):
    from scripts.experiments.main24.states import state_check, prefix
    import hashlib
    f=tmp_path/"raw"
    f.write_bytes(b'1\r\n2\r\n3\r\n')
    assert prefix(f,2)==hashlib.sha256(b'1\r\n2\r\n').hexdigest()
    with pytest.raises(AssertionError):
        prefix(f,4)
    key="layer0.lora_A.default.weight"
    exported=key.replace(".default.",".")
    w=torch.ones(4)
    state={key:w,key+".step":torch.tensor(8.), key+".exp_avg":w/10,key+".exp_avg_sq":w/20}
    old={exported:torch.zeros_like(w)}
    new,result=state_check(old,state,8,{exported:w})
    assert result==dict(changed=1,norm=2,final_matched=True)
    assert torch.equal(new[exported],w)
    for val in [dict(state,**{key+".step":torch.tensor(7.)}),
                dict(state,**{key+".exp_avg_sq":-w}),
                dict(state,**{key:w*math.nan})]:
        with pytest.raises(AssertionError):
            state_check(old,val,8)
    with pytest.raises(AssertionError):
        state_check(old,state,8,old)


def test_local_mask_exercise_is_separate(tmp_path):
    from scripts.experiments.main24 import maskcheck
    from scripts.experiments.main24.window import locate
    from scripts.experiments.main24.verify import tokenizer
    j=tmp_path/"masktrace01"
    execute.package(j,"local",True)
    cfg,files=local_train.scripts(j,"local")
    for fn,code in files.items():
        compile(code,fn,"exec")
    assert "recorded.py" in files and "on_policy=False" in files["gpu.py"]
    assert "learn.step(" in files["gpu.py"] and "bridge.sample=native" in files["gpu.py"]
    x=rows(j/"payload/fit.jsonl")
    cases=maskcheck.cases()
    assert [v["i"] for v in cases]==[1,2,3,14]
    for case in cases:
        hit=locate(x[case["i"]-1],case["tokens"],tokenizer())
        assert (hit["kind"] if hit else None)==case["title"]
        assert ([hit["start"],hit["end"]] if hit else [0,len(case["tokens"])])==case["expected"]
    control=tmp_path/"desklocal_smoke61"
    execute.package(control,"local",True)
    live,src=local_train.scripts(control,"local")
    assert cfg==live and "recorded.py" not in src and "recorded_sample" not in src["gpu.py"]
    assert "tr.generate(net,ps,tok)" in src["gpu.py"]
    with pytest.raises(AssertionError):
        maskcheck.instrument(control,cfg,src)


def test_teacher_change_direction():
    from scripts.experiments.main24.trace import count_changes
    from scripts.experiments.main24 import read
    data=rows(R/"teacher01/paired.jsonl")
    for name in ["generic","clean"]:
        selected=[x for x in data if x["control"]==name]
        changes=count_changes(selected)
        assert changes==read(R/"trace01/verified.json")["paired"][name]
        assert changes["all"]["n"]==79 and changes["both_types"]["n"]==18
        assert changes["all"]["both"]==(30 if name=="generic" else 27)


def test_memory_variant_keeps_loss_and_earlier_packages(tmp_path):
    from scripts.experiments.main24 import read, sha
    old=R/"deskequal_smoke61"
    cfg,regular=local_train.scripts(old,"equal")
    for name,src in regular.items():
        assert src==(old/name).read_text("utf8")
        assert sha(old/name)==read(old/"bind.json")["local_code"][name]
    lean=tmp_path/"deskequal_smoke62"
    execute.package(lean,"equal",True)
    other,files=local_train.scripts(lean,"equal")
    assert cfg==other
    assert set(files)==set(regular)|{"lean_gpu.py"}
    assert files["replay_gpu.py"]==regular["replay_gpu.py"]
    assert "lean.install(" in files["gpu.py"] and "lean.attach(opt,out)" in files["gpu.py"]
    assert regular["gpu.py"]=="".join(l for l in files["gpu.py"].splitlines(True)
                                   if not l.startswith(("lean.","import lean_gpu ")))
    for name,src in files.items():
        compile(src,name,"exec")
    example={"main.py":'import boot,runpy\nrunpy.run_path("payload/fast_gpu.py",run_name="__main__")\n'}
    data=replay.augment(R/"deskfast_fit62",example)
    assert "lean.install" in data["main.py"] and "lean.attach" not in data["main.py"]
    compile(data["main.py"],"main.py","exec")
