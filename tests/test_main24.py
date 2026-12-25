from pathlib import Path
import inspect
import json
import math
import zipfile

import pytest
import torch

from scripts.experiments.main24 import (
    OLD, R, DEV, FIT, HERE, START, TEACHER, J, rows, read, sha, verify_plan,
)
from scripts.experiments.main24 import run, execute, verify
from scripts.experiments.main24.learn import forward_kl, check_logits_grad, traced


@pytest.mark.parametrize("n", [1, 7, 8, 9, 192])
@pytest.mark.parametrize("local", [True,False])
def test_forward(n,local):
    torch.manual_seed(220+n)
    s=torch.randn(n,19,requires_grad=True)
    t=torch.randn(n,19,requires_grad=True)
    a,b=(n//3,n-n//3) if local else (0,n)
    loss=forward_kl(s,t,a,b)
    (loss/8).backward()
    q=s.detach().double().softmax(-1)
    p=t.detach().double().softmax(-1)
    want=(p*(p.log()-q.log())).sum(-1)[a:b].mean()
    assert loss.item()==pytest.approx(want.item(),abs=7e-7)
    assert t.grad is None
    assert check_logits_grad(s,4,a,b,teacher=t)<1e-5
    expected=torch.zeros_like(q)
    expected[a:b]=(q-p)[a:b]/(8*(b-a))
    torch.testing.assert_close(s.grad.double(),expected,rtol=2e-4,atol=2e-8)


def test_ce_grad_and_empty_window():
    s=torch.randn(29,17,requires_grad=True)
    idx=torch.arange(29)%17
    (torch.nn.functional.cross_entropy(s,idx)/8).backward()
    assert check_logits_grad(s,4,0,len(idx),hard=idx)<1e-5
    with pytest.raises(AssertionError):
        check_logits_grad(s,4,0,len(idx),hard=idx.roll(1))
    for a,b in [(-1,4),(1,1),(0,32)]:
        with pytest.raises(AssertionError):
            forward_kl(s,s.detach(),a,b)


def test_shift_uses_real_inputs():
    class Net(torch.nn.Module):
        active_adapter="default"
        def forward(self,input_ids,logits_to_keep):
            return input_ids[0,-logits_to_keep:]
    net=Net()
    def real(model,p,r):
        return model(input_ids=torch.tensor([p+r[:-1]]),logits_to_keep=len(r))
    assert traced(real,net,[1,2,3],[4,5],"default").tolist()==[3,4]
    with pytest.raises(AssertionError):
        traced(lambda m,p,r:real(m,p+[4],r),net,[1,2,3],[4,5],"default")
    assert not net._forward_pre_hooks


def test_package(tmp_path):
    batch=verify_plan()
    assert len(batch["fit"])==128 and len(batch["dev"])==140 and START!=TEACHER
    assert batch["opening_multiplier"]==1 and batch["ce"]==batch["forward_kl"]==.5
    a=tmp_path/"equal_smoke01"
    b=tmp_path/"equal_fit01"
    execute.package(a,"equal",True)
    execute.package(b,"equal",False)
    assert execute.validate_inputs(a)==dict(execute.validate_inputs(b),smoke=True)
    assert run.queued is execute.queued and "flock -w 14400 8" in inspect.getsource(execute.queued)
    assert sha(a/"payload/fit.jsonl")==sha(FIT)
    with (b/"payload/dev.jsonl").open("ab") as fp:
        fp.write(b" ")
    with pytest.raises(AssertionError):
        execute.validate_inputs(b)


def test_archive():
    assert read(OLD/"payload/bind.json")["start"]==START
    assert read(OLD/"verified.json")["teacher"]==TEACHER
    z=zipfile.ZipFile(OLD/"payload/code.zip")
    text=z.read("scripts/experiments/study_cards/bridge_opd.py").decode()
    assert "w[:8] = 3" in text and "w.sum()" in text
    assert "w[:8]" not in inspect.getsource(forward_kl)
    v=read(OLD/"result/done.json")
    report=verify.check_updates(OLD,v)
    assert report["effective_l2"]==pytest.approx(read(OLD/"verified.json")["l2"])
    assert verify.check_predictions(rows(OLD/"result/responses.jsonl"),rows(J/"baseline.jsonl"))["correct"]==111
    for x in rows(OLD/"result/rollouts.jsonl"):
        assert verify.tokenizer().decode(x["tokens"],skip_special_tokens=False)==x["response"]
    assert "from original import" in (HERE/"learn.py").read_text("utf8")
