"""Offline full-vocabulary verification and paired direct logit-gradient differences.

For a fixed student, g_left - g_right = (P_right - P_left) * 0.5 / (4*N).
No absolute student distribution is reconstructed from the last trained checkpoint.
"""
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path
from statistics import mean
import sys
import numpy as np
from . import replay_prefix as rp

VOCAB=152064
PAIRS=[(l,r) for r,l in combinations(rp.ARMS,2)]


def decode(raw,fmt):
    """Restore the original FP32 values before re-normalizing over all 152064 tokens."""
    if fmt=="bfloat16":
        return (np.frombuffer(raw,dtype="<u2").astype("<u4")<<16).view("<f4")
    return np.frombuffer(raw,dtype={"float32":"<f4","float16":"<f2"}[fmt]).astype("<f4")


def probabilities(z):
    assert z.ndim==1 and len(z)>0 and np.isfinite(z).all()
    y=z.astype(np.float64)
    m=y.max()
    ex=np.exp(y-m)
    total=ex.sum()
    p=ex/total
    assert np.isfinite(p).all() and abs(p.sum()-1)<1.e-12
    return p,float(m+np.log(total))


def direct_change(p_left,p_right,n):
    """Vector for the same sampled prefix, same student state, changing only the teacher."""
    assert type(n) is int and n>0 and p_left.shape==p_right.shape and p_left.ndim==1
    return (p_right.astype(np.float64)-p_left.astype(np.float64))*(.5/(4*n))


def unpack(file,r):
    assert r["format"]==r["dtype"] or r["dtype"]=="float32"
    assert r["bytes"]==VOCAB*(4 if r["format"]=="float32" else 2)
    assert r["offset"]==file.tell()
    raw=file.read(r["bytes"])
    assert len(raw)==r["bytes"] and hashlib.sha256(raw).hexdigest()==r["sha"]
    z=decode(raw,r["format"])
    assert z.shape==(VOCAB,) and np.isfinite(z).all()
    p,log_z=probabilities(z)
    assert list(z[r["labels"]])==r["logits"] and int(z.argmax())==r["argmax"]
    np.testing.assert_allclose(p[r["labels"]],r["probs"],rtol=3.e-5,atol=1.e-12)
    assert abs(r["mass"]-1.)<=3.e-5 and abs(log_z-r["logsumexp"])<=3.e-5
    return z,p


def vocabulary(job,i,arm):
    """Read a verified GPU directory. i is one-based. Returns full logits and probabilities."""
    assert 1<=i<=128 and len(arm)==1 and arm in rp.ARMS
    folder=Path(job)/"result"
    done=rp.read(folder/"done.json")
    assert rp.sha(folder/"readout.jsonl")==done["files"]["readout.jsonl"]
    r=rp.rows(folder/"readout.jsonl")[(i-1)*4+rp.ARMS.index(arm)]
    assert r["arm"]==arm and r["i"]==i
    with (folder/"logits.bin").open("rb") as f:
        f.seek(r["offset"])
        return unpack(f,r)


def gradient_difference(job,i,left,right):
    """Whole-vocabulary left-minus-right gradient on logits. Includes 0.5/(4*N)."""
    assert left!=right
    _,p=vocabulary(job,i,left)
    _,q=vocabulary(job,i,right)
    original=Path(job).parent/"E_full01_gpu/result/rollouts.jsonl"
    assert rp.sha(original)==rp.ROLLOUT
    r=rp.rows(original)[i-1]
    assert r["i"]==i-1
    return direct_change(p,q,len(r["tokens"]))


def check_identity(event,r,arm):
    k=event["read_pos"]
    p=event["prompts"][arm]
    s=event["tokens"]
    assert r["arm"]==arm and r["labels"]==[*rp.LABELS,s[k]]
    assert all(event[t]==r[t] for t in ("i","id","pos","read_pos","hit","n","samples_sha","prefix_sha"))
    assert r["absolute"]==event["offsets"][arm]==len(p)-1+k and r["teacher_offset"]==len(p)-1
    assert r["prompt"]==rp.bind(p) and r["input"]==rp.bind(p+s[:-1]) and r["prefix_input"]==rp.bind(p+s[:k])
    assert rp.bind(s)==r["samples_sha"] and rp.bind(s[:k])==r["prefix_sha"]
    assert len(s)==r["n"] and len(p)+len(s)<=32768
    assert (event["hit"] and k==event["pos"] and s[k] in rp.LABELS) or (
           not event["hit"] and k==0 and event["pos"] is None)


def summarize(rows):
    if not rows:
        return dict(n=0)
    groups={}; shifts={}
    for a in rp.ARMS:
        values=[x[a+"_gap"] for x in rows]
        groups[a]=dict(prefer_correct=sum(v>0 for v in values),prefer_wrong=sum(v<0 for v in values),
                       tie=sum(v==0 for v in values),mean_logit_gap=mean(values),
                       mean_full_p_correct=mean(x[a+"_p_right"] for x in rows),
                       mean_full_p_wrong=mean(x[a+"_p_wrong"] for x in rows),
                       mean_other_mass=mean(x[a+"_other"] for x in rows))
    for a,b in PAIRS:
        name=a+"-"+b
        gaps=[x[name+"_gap_delta"] for x in rows]
        grad=[x[name+"_dg_gap"] for x in rows]
        shifts[name]=dict(higher_correct_minus_wrong=sum(v>0 for v in gaps),lower=sum(v<0 for v in gaps),
             tied=sum(v==0 for v in gaps),mean_logit_change=mean(gaps),
             mean_full_p_correct_change=mean(x[a+"_p_right"]-x[b+"_p_right"] for x in rows),
             mean_full_p_wrong_change=mean(x[a+"_p_wrong"]-x[b+"_p_wrong"] for x in rows),
             mean_direct_gradient_gap_delta=mean(grad),
             descent_favors_correct_vs_other_teacher=sum(v<0 for v in grad),
             descent_favors_wrong_vs_other_teacher=sum(v>0 for v in grad),
             descent_tied=sum(v==0 for v in grad))
    return dict(n=len(rows),groups=groups,teacher_differences=shifts)


def event_metrics(event,values):
    i=event["i"]
    target=event["target"]
    right,wrong=rp.LABELS
    x={k:event[k] for k in ("i","id","step","hit","pos","read_pos","phrase","target","n","position_scale",
        "noncanonical_prefix","prefix_sha","samples_sha","observed_E_grad_norm")}
    x["purpose"]="observed_prefix" if x["hit"] else "first_token_control_only"
    for arm,(z,p) in values.items():
        x.update({arm+"_"+k:float(v) for k,v in dict(logit_right=z[right],logit_wrong=z[wrong],
                 gap=float(z[right])-float(z[wrong]),p_right=p[right],p_wrong=p[wrong],
                 other=1.-p[right]-p[wrong],sampled_p=p[target]).items()})
        x[arm+"_argmax"]=int(z.argmax())
        x[arm+"_absolute"]=event["offsets"][arm]
    for a,b in PAIRS:
        name=a+"-"+b
        g=direct_change(values[a][1],values[b][1],event["n"])
        assert np.isfinite(g).all() and abs(g.sum())<1.e-12
        x.update({name+"_"+k:float(v) for k,v in dict(
                 gap_delta=x[a+"_gap"]-x[b+"_gap"],dg_right=g[right],dg_wrong=g[wrong],
                 dg_gap=g[right]-g[wrong],dg_sampled=g[target],dg_full_l2=np.sqrt(np.sum(g*g)),
                 dg_max_absolute=np.abs(g).max()).items()})
    if i<=4:
        # Before the first optimizer step the public snapshot and the student are equal.
        # Its E-B norm should recover the recorded E gradient norm, within BF16 rounding.
        expected=x["E-B_dg_full_l2"]
        actual=event["observed_E_grad_norm"]
        x["first_step_norm_relative_error"]=abs(expected-actual)/max(1.e-30,expected)
    else:
        x["first_step_norm_relative_error"]=None
    return x


def verify(out,job):
    assert __debug__ and job.endswith("_gpu") and Path(job).name==job
    root=out.parent
    stage=root/job
    folder=stage/"result"
    cfg=rp.read(stage/"config.json")
    plan=rp.read(root/job[:-4]/"plan.json")
    prep=root/plan["prep"]
    files=cfg["files"]
    assert cfg["uuid"]==plan["uuid"] and cfg["port"]==plan["port"]
    assert plan["files"]==files and files["replay_prefix_gpu.py"]==rp.sha(Path(__file__).with_name("replay_prefix_gpu.py"))
    assert files["replay_prefix.py"]==rp.sha(Path(rp.__file__))
    assert rp.sha(stage/"return.tgz")==rp.read(stage/"transfer.json")["sha"]
    assert files["panel.jsonl"]==rp.sha(prep/"panel.jsonl")==rp.read(prep/"verified.json")["panel"]
    assert files["rollouts.jsonl"]==rp.ROLLOUT and files["bind.json"]==rp.BIND and files["verified.json"]==rp.VERIFIED
    assert files["materials.jsonl"]==rp.PANEL
    assert all(files[k]==v for k,v in rp.read(root/"E_full01_gpu/config.json")["files"].items())
    events,_=rp.panel(root)
    assert events==rp.rows(prep/"panel.jsonl")
    done=rp.read(folder/"done.json")
    expected=dict(parent=rp.PARENT,weights_unchanged=True,base=rp.BASE,vocab=VOCAB,api=0,
             updates=0,batch=1,cache=False,n=128,arms=rp.ARMS,forwards=512,
             hit=sum(x["hit"] for x in events),material=rp.PANEL,rollout=rp.ROLLOUT,
             panel=files["panel.jsonl"],code=files["replay_prefix_gpu.py"],
             prior=files["prior.py"],learn=files["learn.py"],bundle=files["code.zip"],seed=42)
    assert all(done[k]==v for k,v in expected.items()) and done["initial"]["weights_sha256"]==rp.INITIAL
    assert done["files"]=={k:rp.sha(folder/k) for k in ("readout.jsonl","logits.bin")}
    rp.write(out/"config.json",dict(job=job,entry=rp.sha(Path(__file__)),done=rp.sha(folder/"done.json"),api=0,gpu=0))
    raw=rp.rows(folder/"readout.jsonl")
    assert len(raw)==512 and Counter(r["format"] for r in raw)==done["precision"]
    final=[]
    with (folder/"logits.bin").open("rb") as f:
        for i,event in enumerate(events):
            values={}
            for j,arm in enumerate(rp.ARMS):
                r=raw[4*i+j]
                check_identity(event,r,arm)
                values[arm]=unpack(f,r)
            if event["prompts"]["B"]==event["prompts"]["D"]:
                assert np.array_equal(values["B"][0],values["D"][0])
            final.append(event_metrics(event,values))
        assert f.read(1)==b""
    anchor=[dict(i=x["i"],expected=x["E-B_dg_full_l2"],observed=x["observed_E_grad_norm"],
                 relative_error=x["first_step_norm_relative_error"]) for x in final[:4]]
    rp.write(out/"first_step.json",anchor)
    assert max(x["relative_error"] for x in anchor)<.012,anchor
    hits=[x for x in final if x["hit"]]
    controls=[x for x in final if not x["hit"]]
    assert len(final)==128 and len(hits)==79 and len(controls)==49
    assert all(x["pos"] is not None for x in hits)
    rp.tabulate(out/"all128.csv",final)
    rp.tabulate(out/"hits79.csv",hits)
    rp.save(out/"events.jsonl",final)
    report=dict(n=128,hits=summarize(hits),first_token_controls_only=len(controls),first_step=anchor,
         readouts=512,receipt=done,kl_positions=sum(x["n"] for x in final),updates=0,api=0,
         files={k:rp.sha(out/k) for k in ("all128.csv","hits79.csv","events.jsonl","first_step.json")},
         caveat="Teacher-only conditional comparison on sampled E token histories. No automatic assignment "
                "of a referenced problem, factual correctness, training effect or student parameter gradient.")
    rp.write(out/"verified.json",report)
    print(json_report(report))


def json_report(report):
    return dict(n=report["n"],hits=report["hits"]["n"],controls=report["first_token_controls_only"],
                E_minus_B=report["hits"]["teacher_differences"]["E-B"])


if __name__=="__main__":
    verify(Path(sys.argv[1]),sys.argv[2])
