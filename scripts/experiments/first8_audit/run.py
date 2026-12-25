"""Read-only CPU analysis of saved logits-gradient norms and draft evidence."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import traceback

from tokenizers import Tokenizer
from scripts.experiments.dk_teacher128.inputs import validate

ROOT = Path("outputs/pa_opsd")
DK = ROOT / "dk_teacher128_20261220_r1"
G = ROOT / "grounded_opd_bupt_20261215_r1/uniform"
TOKEN = ROOT / "gold_evidence_first/opd_variants/anchor/tokenizer.json"
BRIDGE = Path("scripts/experiments/study_cards/bridge_opd.py")
IDS = re.compile(r"\[(\d+)\]")
PRAISE = re.compile(r"非常棒|很棒|做得好|做对了|答对了|算对了|做得很棒|做得非常棒")
MATH = re.compile(r"[+＋−\-×÷=＝*/]|加上|减去|乘以|除以")
POS = re.compile(r"^(?:这|那|一|道|题|中|里|上|，|,|的|你|就|也|可|是|时|做|之前|表现|得|在|了|都|已经|[ \t]){0,13}(?:非常棒|很棒|做得好|做对了|答对了|算对了|正确地|准确地)")
ARMS = {"joint420": G/"rollouts.jsonl", **{a: DK/(a+"01/result/rollouts.jsonl") for a in ("joint","feedback")}}


def lines(p):
    return [json.loads(l) for l in p.read_text(encoding="utf8").splitlines()]


def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def emit(p, rows):
    p.write_text("".join(json.dumps(x, ensure_ascii=False, allow_nan=False)+"\n" for x in rows), encoding="utf8")


def factor(i, n):
    return (n + 2*min(8,n))/(n*(3 if i<8 else 1))


def verify():
    # Execute only the original loss function, without importing any GPU code.
    import torch
    node = next(n for n in ast.parse(BRIDGE.read_text(encoding="utf8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "loss_fn")
    env = dict(torch=torch)
    exec(compile(ast.Module([node], type_ignores=[]), str(BRIDGE), "exec"), env)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    errors = {}
    for n in [3,8,9,64,141,192]:
        s, t = [torch.randn(n, 47, requires_grad=True) for _ in range(2)]
        env["loss_fn"](s,t,"forward").backward()
        assert t.grad is None
        g = s.grad.clone()
        s.grad = None
        target = t.detach().log_softmax(-1)
        (target.exp()*(target-s.log_softmax(-1))).sum(-1).mean().backward()
        err = (s.grad-g*torch.tensor([factor(i,n) for i in range(n)])[:,None]).abs().max().item()
        assert err < 1e-6
        errors[n] = err
    return errors


def card(prompt):
    q = re.search(r"当前题\n\[(\d+)\]",prompt)[1]
    notes = json.JSONDecoder().raw_decode(prompt.split("学情记录\n",1)[1])[0]
    visible = {}
    for record in notes["可引用历史"]:
        idx = IDS.match(record)[1]
        visible.setdefault(idx,set()).add(record.split("结果: ")[-1].strip())
    return q, {k:sorted(v) for k,v in visible.items()}


def scan(s, q, visible):
    hits = {}
    for m in IDS.finditer(s):
        k = m[1]
        if k == q:
            continue
        if k not in visible:
            hits[k] = "公开卡没有该编号。核实后再引用，不能据此声称学生从未做过。"
        elif visible[k] == ["错误"] and POS.match(s[m.end():]):
            hits[k] = "卡中该题只记录了答错。核对是否把这题当作成功经历，允许如实回顾或鼓励。"
    return hits


def spans(t, ids, s):
    # Map emitted token boundaries to unicode intervals, including split UTF-8.
    ends = [0]
    for i in range(1,len(ids)+1):
        prefix = t.decode(ids[:i],skip_special_tokens=False)
        ends.append(len(prefix.rstrip("\ufffd")) if i<len(ids) else len(s))
    assert prefix == s and ends == sorted(ends)
    refs = list(IDS.finditer(s))
    out = {}
    for key, parts in [("id",refs),("op",list(MATH.finditer(s))),("praise",list(PRAISE.finditer(s)))]:
        out[key] = [i for i in range(len(ids)) if any(ends[i]<m.end() and ends[i+1]>m.start()
                                                     and ends[i+1]>ends[i] for m in parts)]
    return out


def compute(t, r):
    ids, text, g = r["tokens"],r["response"],r["kl_gradient"]
    n = len(g)
    assert n==len(ids) and all(math.isfinite(v) and v>=0 for v in g) and max(g)>0
    assert abs(r["weight"]-.5)<1e-6
    marks = spans(t,ids,text)
    q,visible = card(t.decode(r["prompt"]))
    u = [v*factor(i,n) for i,v in enumerate(g)]
    a = dict(id=r["id"], q=q,visible=visible, n=n, eos=ids[-1]==151645, text=text,
             intro=text.startswith("小同学"), marks=marks, flags=scan(text,q,visible))
    for key,v in [("orig",g),("equal",u)]:
        a[key] = dict(head=sum(v[:8]), total=sum(v), share=sum(v[:8])/sum(v),
                      square=sum(x*x for x in v[:8])/sum(x*x for x in v),
                      **{k:sum(v[i] for i in idx) for k,idx in marks.items()})
    return a


def summarize(rs):
    out = dict(n=len(rs),questions=len(set(r["q"] for r in rs)), tokens=sum(r["n"] for r in rs),
               eos=sum(r["eos"] for r in rs), intro=sum(r["intro"] for r in rs),
               flags=sum(bool(r["flags"]) for r in rs))
    for name in ("id","op","praise"):
        pos = [r["marks"][name][0]+1 for r in rs if r["marks"][name]]
        out[name] = dict(count=len(pos),early=sum(i<=8 for i in pos),median=statistics.median(pos) if pos else None)
    for name in ("orig","equal"):
        out[name] = {k:statistics.mean(r[name][k] for r in rs) for k in ("share","square")}
        out[name]["pooled"] = sum(r[name]["head"] for r in rs)/sum(r[name]["total"] for r in rs)
    for key in ("id","op","praise"):
        denom = sum(r["orig"][key] for r in rs)
        out[key]["scale"] = sum(r["equal"][key] for r in rs)/denom if denom else None
    return out


def main(out):
    paths = [TOKEN,BRIDGE,G/"config.json",DK/"plan.json",DK/"draft.jsonl",DK/"feedback_source.jsonl",
             Path("scripts/experiments/dk_teacher128/inputs.py"),Path("scripts/experiments/dk_teacher128/learn.py"),
             Path("scripts/experiments/study_cards/grounded_opd/run.py"),*ARMS.values()]
    write(out/"inputs.json",{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    old,new = [json.loads(p.read_text(encoding="utf8")) for p in [G/"config.json",DK/"plan.json"]]
    assert old["parent"] == new["parent"] and old["seed"]==new["seed"]==42
    write(out/"config.json",dict(parent=old["parent"],seed=42,early=8,weight=[3,1],updates=0,api=0))
    tok=Tokenizer.from_file(str(TOKEN))
    raw={k:lines(p) for k,p in ARMS.items()}
    rows={}
    summary={}
    for arm,rr in raw.items():
        assert len(rr)==len(set(r["id"] for r in rr))==(420 if arm=="joint420" else 128)
        rs=rows[arm]=[compute(tok,r) for r in rr]
        emit(out/(arm+".jsonl"),rs)
        summary[arm]=summarize(rs)
        summary[arm]["complete"]=summarize([r for r in rs if r["eos"]])
        print(arm,summary[arm]["share"] if "share" in summary[arm] else summary[arm]["orig"])
    assert {x["id"] for x in rows["joint"]} <= {x["id"] for x in rows["joint420"]}
    pairs=[]
    for d,f,x,y,r in zip(lines(DK/"draft.jsonl"),lines(DK/"feedback_source.jsonl"),
                         raw["joint"],raw["feedback"],rows["feedback"],strict=True):
        assert d["id"]==f["id"]==x["id"]==y["id"]==r["id"] and x["prompt"]==y["prompt"]==d["prompt"]
        assert f["used"]==validate(f["text"],d["content"])==(x["teacher"]!=y["teacher"])
        a,b=scan(d["content"],r["q"],r["visible"]),r["flags"]
        pairs.append(dict(display=f["i"]+1,id=r["id"],q=r["q"],used=f["used"],feedback=f["text"],
                          before=d["content"],now=r["text"],old_flags=a,new_flags=b,visible=r["visible"],
                          same_quote=validate(f["text"],r["text"]) if f["used"] else None,
                          joint_quote=validate(f["text"],x["response"]) if f["used"] else None,
                          exact=d["tokens"]==y["tokens"],n=r["n"],eos=r["eos"]))
    emit(out/"feedback_pairs.jsonl",pairs)
    used=[p for p in pairs if p["used"]]
    summary["feedback_checks"] = dict(used=len(used),quote=sum(p["same_quote"] for p in used),
        joint_quote=sum(p["joint_quote"] for p in used),unchanged=sum(p["exact"] for p in pairs),
        old_flags=sum(bool(p["old_flags"]) for p in pairs),current_flags=sum(bool(p["new_flags"]) for p in pairs),
        same_number=sum(bool(p["new_flags"].keys() & p["old_flags"].keys()) for p in pairs),
        old_not_flagged=sum(bool(p["new_flags"]) and not p["old_flags"] for p in pairs))
    write(out/"summary.json",summary)
    write(out/"selftest.json",verify())


if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    target=Path(sys.argv[1])
    target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,target/"run.py")
    write(target/"status.json",dict(status="started",args=sys.argv))
    with (target/"run.log").open("w",encoding="utf8") as log:
        try:
            from contextlib import redirect_stdout
            with redirect_stdout(log):
                main(target)
            write(target/"status.json",dict(status="ok",args=sys.argv))
        except Exception:
            traceback.print_exc(file=log)
            write(target/"status.json",dict(status="failed",args=sys.argv))
            raise
