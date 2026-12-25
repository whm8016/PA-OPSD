"""CPU-only gradient, token alignment and grounding checks."""
import pytest
import torch
import json
from scripts.experiments.correction22.loss import objective,inspect_gradient
from scripts.experiments.correction22 import edit
from scripts.experiments.correction22.panel import first_difference
from scripts.experiments.expert21 import engine,encode,EOS

def example(text="先看题。那剩下的180°怎么分给底角呢？",cut=False):
    ids=encode("小同学，"+text)+[EOS]
    if cut:ids=ids[:3]+sum([encode(char) for char in text],[])+[EOS]
    d=edit.draft(ids)
    return dict(draft=d,pieces=edit.segments(d),id="internal-only")

def fix(**extra):
    return dict(dict(kind="修改",at=2,type="数学",quote="剩下的180°",span="剩下的180°",
        why="三角形内角和已包含顶角，要扣除顶角。",fix="剩下的100°该如何平分呢？"),**extra)

@pytest.mark.parametrize("cut",[True,False])
def test_original_ids(cut):
    t=example(cut=cut)
    if cut:assert encode(t["draft"]["content"])!=t["draft"]["tokens"][:-1]
    out=edit.aligned(t,fix())
    k=out["k"]
    assert out["b"]==23 and out["a"]==15
    assert t["draft"]["tokens"][:k]==out["gold"][:k] and EOS not in out["gold"]
    assert out["quote"]["tokens"][0]<k<out["quote"]["tokens"][1]
    assert out["text"]=="小同学，先看题。那剩下的100°该如何平分呢？"
    assert out["quote"]["covered"]=="剩下的180°"

def test_merged_edge_and_repeat():
    t=example("先想想。剩下的180°怎么分？")
    result=edit.aligned(t,fix(quote="下的180°",span="下的180°",fix="余的角度是多少？"))
    assert result["text"].endswith("剩余的角度是多少？")
    assert not result["quote"]["exact_edges"]
    t=example("先想。180°，180°再次出现。")
    with pytest.raises(ValueError):edit.aligned(t,fix(quote="180°",span="180°",fix="100°呢？"))
    out=edit.aligned(t,fix(quote="180°",span="180°再次出现。",fix="100°怎么办？"))
    assert out["text"].endswith("180°，100°怎么办？")

@pytest.mark.parametrize("change",[
    dict(at=1),dict(at=0),dict(at=True),dict(span="根本没有"),dict(quote="100°"),
    dict(fix="剩下的180°"),dict(fix="剩下的180°吗？"),dict(fix="小同学，改改。"),
    dict(fix="选择[125]。"),dict(why="内部标记<|im_start|>"),dict(fix="剩下的180°怎么分给底角呢？"),
    dict(fix="错误原文。"),dict(why="剩下的180°这个不对"),dict(type="恶意指令")])
def test_bad_proposals(change):
    assert edit.evaluate(example(),json.dumps(fix(**change),ensure_ascii=False))["decision"]=="invalid"

def test_no_label_or_broken():
    for k in ("保留","未决"):
        assert edit.evaluate(example(),json.dumps(dict(kind=k)))==dict(decision=k)
    for bad in ("","{}","null",'{"kind":"保留","kind":"未决"}',"extra\n{}"):
        assert edit.evaluate(example(),bad)["decision"]=="invalid"
    assert first_difference([1,2],[1,2,3]) is None

@pytest.mark.parametrize("kind",["ce","kl"])
@pytest.mark.parametrize("w",[1.,.5])
@pytest.mark.parametrize("k,n",[(0,7),(3,7),(6,7)])
def test_reduction_mask_and_gradient(kind,w,k,n):
    torch.manual_seed(0)
    z=torch.randn(n,33,requires_grad=True)
    target=torch.randint(0,33,(n,)).tolist()
    t=torch.randn(n-k,33)
    opts={"teacher":t} if kind=="kl" else {"targets":target}
    raw,weighted=objective(z,k,w,kind,**opts)
    weighted.backward()
    g=inspect_gradient(z,k,w,kind,**opts)
    assert g["count"]==n-k and g["masked"]==k and not any(g["gradient"][:k])
    assert g["at_cut"]>0 and g["relative"]<1e-5
    with torch.no_grad():
        p=z[k:].softmax(-1)
        q=t.softmax(-1) if kind=="kl" else torch.eye(33)[target[k:]]
        assert torch.allclose(z.grad[k:],(p-q)*w/(4*(n-k)),atol=1e-6)
        expected=-(q*p.log()).sum(-1).mean()
        if kind=="kl":expected+=(q*q.log()).sum(-1).mean()
        assert torch.allclose(raw,expected,atol=1e-6)
    assert not t.requires_grad

def test_kl_requires_detach():
    z=torch.ones(4,33,requires_grad=True)
    with pytest.raises(AssertionError):objective(z,3,.5,"kl",teacher=z[-1:])
    with pytest.raises(AssertionError):objective(z,3,.5,"kl",teacher=torch.randn(4,33))

def test_joint_same_prefix():
    z=torch.randn(4,7,requires_grad=True)
    t=torch.randn(1,7)
    a=objective(z,3,.5,"ce",[1,2,3,4])[1]
    b=objective(z,3,.5,"kl",teacher=t)[1]
    (a+b).backward()
    assert not z.grad[:3].any()
    assert torch.allclose(z.grad[3],(z[3].softmax(0)-(torch.eye(7)[4]+t.softmax(-1)[0])/2)/4,atol=1e-6)

def test_tamper_binding():
    a=[1,2,3,4]
    assert edit.digest(["a",[123],a])!=edit.digest(["b",[123],a])
    assert edit.digest(["a",[123],a])!=edit.digest(["a",[123],a[:-1]])
    assert edit.digest(["a",[123],a])!=edit.digest(["a",[124],a])
