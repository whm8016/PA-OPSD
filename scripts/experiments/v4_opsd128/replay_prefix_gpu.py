"""One-row, cache-free replay of four teacher distributions on E's exact student samples."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if __package__:
    from . import replay_prefix as rp
else:
    import replay_prefix as rp


def lossless(x):
    """Archive a whole vocabulary vector. Never round nonrepresentable FP32 values."""
    import torch
    assert sys.byteorder=="little" and x.ndim==1 and x.dtype in (torch.float16,torch.bfloat16,torch.float32)
    assert torch.isfinite(x).all()
    y=x.detach().cpu().contiguous()
    if y.dtype==torch.float32:
        for dtype in (torch.bfloat16,torch.float16):
            z=y.to(dtype)
            if torch.equal(z.float().view(torch.int32), y.view(torch.int32)):
                y=z
                break
    raw=y.view(torch.uint8).numpy().tobytes()
    return str(y.dtype).removeprefix("torch."),raw


def run(a):
    import torch
    from transformers import AutoTokenizer, __version__ as tv
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.study_cards.plan_a import train as tr
    from scripts.experiments.study_cards.plan_a import warm
    import deterministic as det
    from prior import traced
    from learn import teacher

    start=time.time()
    out=a.out
    out.mkdir(exist_ok=False)
    assert __debug__ and os.environ["AUTO_POWEROFF"]=="0" and torch.cuda.is_bf16_supported()
    cfg=rp.read("bind.json")
    plan=rp.read("prep.json")
    assert rp.sha("bind.json")==rp.BIND and rp.sha("verified.json")==rp.VERIFIED
    assert rp.sha("rollouts.jsonl")==rp.ROLLOUT and rp.sha("materials.jsonl")==rp.PANEL
    assert rp.sha("replay_prefix.py")==plan["source"] and rp.sha("panel.jsonl")==plan["panel"]
    assert all(rp.sha(k)==v for k,v in cfg["sha"].items())
    assert cfg["arm"]=="E" and not cfg["short"] and cfg["parent"]==rp.PARENT
    assert cfg["batch"]==4 and cfg["kl_position"]=="uniform" and cfg["sampler"]=="default"
    assert rp.bind(tr.op.verified_base(a.pin,a.base))==rp.PIN
    det.require_determinism()
    assert warm.validate(a.adapter)==rp.PARENT
    torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    decode=lambda s:tok.decode(s,skip_special_tokens=True)
    assert tok.eos_token_id==151645 and [tok.encode(w,add_special_tokens=False) for w in "对错"]==[[z] for z in rp.LABELS]
    net=tr.op.baseline.new_student(a.base)
    reduce_mlp_peak(net,training_only=True)
    warm.initialize(net,a.adapter)
    for m in net.modules():
        if isinstance(m,torch.nn.Dropout):
            m.p=0.
    params=[p for p in net.parameters() if p.requires_grad]
    def check():
        warm.audit(net,a.adapter,initial=True)
        assert all(p.grad is None for p in net.parameters())
        key=det.fingerprint(params)
        assert key["params"]==392 and key["numel"]==20185088 and key["weights_sha256"]==rp.INITIAL
        return key
    init=check()
    net.eval()
    assert set(net.generation_config.eos_token_id)==rp.EOS
    panel,fit,trace,limited=map(rp.rows,("panel.jsonl","materials.jsonl","rollouts.jsonl","fit.jsonl"))
    assert len(panel)==128
    vocab=net.config.vocab_size
    assert vocab==152064
    print("model loaded",tv,torch.__version__,vocab,round(time.time()-start,2),flush=True)
    totals=Counter()
    counter=0
    with torch.no_grad(), (out/"logits.bin").open("xb") as b, (out/"readout.jsonl").open("x",encoding="utf8") as f:
        for i,(event,x,r,y) in enumerate(zip(panel,fit,trace,limited,strict=True),1):
            assert event["id"]==x["id"]==r["id"]==y["id"] and i==event["i"]==r["i"]+1
            s=r["tokens"]
            assert event["tokens"]==s and event["original"]==r["response"]==decode(s)
            assert r["kl_range"]==[0,len(s)] and r["kl_weight"]==.5 and r["input_shift_verified"]
            assert event["position_scale"]==.5/(4*len(s)) and event["n"]==len(s)
            assert all(event[k]==v for k,v in rp.select(s,r["response"],decode).items())
            j=event["read_pos"]
            assert 0<=j<len(s) and rp.bind(s[:j])==event["prefix_sha"]
            assert r["kl_gradient"][j]==event["observed_E_grad_norm"]
            assert tr.op.ids(tok,x["public"])==r["prompt"]==event["prompts"]["B"]
            assert tr.op.ids(tok,teacher(y,"E"))==r["teacher"]==event["prompts"]["E"]
            for arm in rp.ARMS:
                p=tr.op.ids(tok,teacher(x,arm))
                assert p==event["prompts"][arm] and len(p)+len(s)<=32768
                assert len(p)-1+j==event["offsets"][arm]
                if arm in ("B","E"):
                    assert len(p)-1==r["student_offset" if arm=="B" else "teacher_offset"]
                calls=[]
                def inspect(model,args,kwargs):
                    assert model.active_adapter=="snapshot" and not model.training
                    assert kwargs["use_cache"] is False and kwargs["logits_to_keep"]==len(s)
                    real=kwargs["input_ids"].tolist()
                    assert real==[p+s[:-1]] and real[0][:len(p)+j]==p+s[:j]
                    calls.append(rp.bind(real[0]))
                handle=net.register_forward_pre_hook(inspect,with_kwargs=True)
                try:
                    logits=traced(tr.frozen,net,p,s,"snapshot")
                finally:
                    handle.remove()
                assert not logits.requires_grad and tuple(logits.shape)==(len(s),vocab)
                assert net.active_adapter=="default" and calls==[rp.bind(p+s[:-1])]
                # In the original E loss row j corresponds to the absolute last input
                # position len(p)-1+j of the causal prefix, never the label s[j].
                row=logits[j]
                prob=row.float().softmax(-1)
                actual=[*rp.LABELS,s[j]]
                packed,raw=lossless(row)
                rec=dict(i=i,id=event["id"],arm=arm,pos=event["pos"],read_pos=j,
                    hit=event["hit"],teacher_offset=len(p)-1,absolute=len(p)-1+j,
                    samples_sha=event["samples_sha"],prefix_sha=event["prefix_sha"],
                    prefix_input=rp.bind(p+s[:j]),input=calls[0],prompt=rp.bind(p),n=len(s),
                    labels=actual,logits=row[actual].float().tolist(),probs=prob[actual].tolist(),
                    logsumexp=float(row.float().logsumexp(0)),mass=float(prob.sum()),
                    argmax=int(prob.argmax()),dtype=str(row.dtype).removeprefix("torch."),format=packed,
                    offset=b.tell(),bytes=len(raw),sha=hashlib.sha256(raw).hexdigest())
                b.write(raw)
                print(json.dumps(rec,ensure_ascii=False,allow_nan=False),file=f)
                counter+=1
                totals[packed]+=1
                del logits,row,prob
            b.flush()
            f.flush()
            if i%4==0:
                print("students",i,"forwards",counter,"elapsed",round(time.time()-start,2),flush=True)
    assert counter==512 and check()==init
    rp.write(out/"done.json",dict(parent=rp.PARENT,initial=init,weights_unchanged=True,
          base=rp.BASE,precision=dict(totals),vocab=vocab,api=0,updates=0,batch=1,cache=False,
          n=128,arms=rp.ARMS,forwards=counter,hit=plan["hits"],material=rp.PANEL,
          rollout=rp.ROLLOUT,panel=plan["panel"],code=rp.sha(Path(__file__)),
          prior=cfg["sha"]["prior.py"],learn=cfg["sha"]["learn.py"],bundle=cfg["sha"]["code.zip"],
          seed=42,peak=torch.cuda.max_memory_allocated(),torch=torch.__version__,transformers=tv,
          gpu=torch.cuda.get_device_name(),seconds=time.time()-start,
          files={s:rp.sha(out/s) for s in ("logits.bin","readout.jsonl")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("base","adapter","pin","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    run(parser.parse_args())
