import inspect
import sys
import types
import zipfile

import pytest
import torch

from scripts.experiments.main24 import OLD, R, desk, execute, local_train, memory_local, rows, sha
from scripts.experiments.main24.learn import check_logits_grad, forward_kl


def test_local_loading_does_not_change_objective():
    src = inspect.getsource(desk.launch)
    assert "CREATE_NO_WINDOW" in src and "DEVNULL" in src
    for training in [True,False]:
        text = desk.boot(training)
        compile(text,"boot.py","exec")
        assert R.name in text and 'sha(Path("bind.json"))' in text
        assert ("gradient_checkpointing_enable" in text)==training
        assert 'not ctypes.windll.kernel32.GetConsoleWindow()' in text
        assert 'bnb_4bit_quant_type="nf4"' in text
        assert "release_embedding(base,net,torch,cfg,out)" in text
    assert "HF_HUB_OFFLINE" in inspect.getsource(desk.compute_env)
    assert "OPSD_correction22_single_local_card" in desk.LOCK


@pytest.mark.parametrize("kind",["control","equal","feedback","local"])
def test_offline_package(tmp_path,kind):
    a=tmp_path/("desk"+kind+"_smoke51")
    b=tmp_path/("desk"+kind+"_fit51")
    for i,job in enumerate((a,b)):
        execute.package(job,kind,i==0)
        cfg,codes=local_train.scripts(job,kind)
        assert cfg["opening_multiplier"]==(3 if kind=="control" else 1)
        assert len(rows(job/"payload/fit.jsonl"))==128
        assert len(rows(job/"payload/dev.jsonl"))==140
        assert sha(job/"payload/gpu.py")==sha(OLD/"payload/gpu.py")
        for name,src in codes.items():
            compile(src,name,"exec")
        assert 'read("result/rollouts")' in codes["gpu.py"]
        assert "AdamW(params,lr=5e-5,weight_decay=0)" in codes["gpu.py"]
        assert "torch.manual_seed(42+i)" in codes["gpu.py"]
        assert 'tr.generate(net,ps,tok)' in codes["gpu.py"]
    assert execute.validate_inputs(a)==dict(execute.validate_inputs(b),smoke=True)


@pytest.mark.parametrize("n",[4,8,25,192,275])
def test_chunked_gradcheck(n):
    torch.manual_seed(41+n)
    x=torch.randn(n,31,requires_grad=True)
    g=torch.randn_like(x)
    labels=torch.arange(n)%31
    (torch.nn.functional.cross_entropy(x,labels)/8).backward()
    assert check_logits_grad(x,4,0,n,hard=labels)<1e-5
    x.grad=None
    (forward_kl(x,g,1,n-1)/8).backward()
    assert check_logits_grad(x,4,1,n-1,teacher=g)<1e-5
    x.grad=None
    # Execute only the original weighted function from the pinned upstream bundle.
    import ast
    with zipfile.ZipFile(OLD/"payload/code.zip") as z:
        src=z.read("scripts/experiments/study_cards/bridge_opd.py").decode()
    fn=next(f for f in ast.parse(src).body if getattr(f,"name","")=="loss_fn")
    loc={"torch":torch}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"loss.py","exec"),loc)
    (loc["loss_fn"](x,g,"forward")/8).backward()
    assert check_logits_grad(x,4,0,n,teacher=g,historical=True)<1e-5
    if n>8:
        with pytest.raises(AssertionError):
            check_logits_grad(x,4,0,n,teacher=g)


def test_base_cache_checks_metadata(tmp_path,monkeypatch):
    stub=tmp_path/"model"
    stub.mkdir()
    file=stub/"fake.txt"
    file.write_bytes(b"verified")
    one=tmp_path/"outputs/pa_opsd/experiment/desk1/result"
    two=tmp_path/"outputs/pa_opsd/experiment/desk2/result"
    one.mkdir(parents=True)
    two.mkdir(parents=True)
    cfg=dict(cache=None,base_files={file.name:sha(file)},stamps={file.name:desk.stat(file)})
    memory_local.verify_base(stub,cfg,one)
    proof=one/"base.json"
    cfg.update(cache=dict(path=str(proof.relative_to(tmp_path)),digest=sha(proof)))
    monkeypatch.chdir(two.parent)
    memory_local.verify_base(stub,cfg,two)
    file.write_bytes(b"not verified")
    with pytest.raises(AssertionError):
        memory_local.verify_base(stub,cfg,two)
