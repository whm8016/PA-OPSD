"""Replay unchanged full-prefix calls and inspect their complete next-token normalizers."""
import argparse
import json
import os
from pathlib import Path
import time

if __package__:
    from . import dev_readout as d
else:
    import dev_readout as d

n=d.n
VOCAB=152064
TOKENIZER=151665
CORE=[(32664,"对"),(28726,"错"),(106670,"错了"),(32100,"错误"),(38182,"过"),
      (102346,"过了"),(88991,"正确"),(105045,"正确的")]


def labels(decode):
    """Keep all single tokens starting 对/错/过 for sensitivity checks, without merging meanings."""
    found={i:t for i in range(TOKENIZER) if (t:=decode(i)).startswith(("对","错","过"))}
    assert len(found)==81
    assert all(decode(i)==t for i,t in CORE)
    extra=[(i,t) for i,t in found.items() if i not in dict(CORE)]
    result=[dict(id=i,text=t) for i,t in CORE+extra]
    assert len(result)==len({r["id"] for r in result})==83
    return result


def plans(fit,dev,prompt,encode):
    p,s,links=n.build(fit,prompt,encode)
    b=n.schedule(p,s,links,"full")
    assert len(links)==1734 and sum(map(len,links.values()))==1800
    teacher=dict(prompts=p,suffixes=s,batches=b)
    p,s,b=d.build(dev,prompt,encode)
    student=dict(prompts=p,suffixes=s,batches=b)
    assert sum(map(len,b))==524 and len(b)==66
    # Each core form can follow the entire decoded quotation as exactly one token.
    for text in {r["prefix"] for r in list(n.events(fit).values())+d.inventory(dev)[0]}:
        seq=encode(text)
        for token,word in CORE:
            assert encode(text+word)==seq+[token], (word,text)
    return dict(natural=teacher,dev=student),links


def compact(z,ids):
    """Normalize the unchanged logits in FP64. Resolve ties by ascending token ID."""
    import torch
    assert z.ndim==2 and z.shape[1]==VOCAB and not z.requires_grad
    z=z.float()
    assert torch.isfinite(z).all()
    # Long flat tails can accumulate >1e-5 normalization error in FP32.
    den=z.double()
    prob=torch.softmax(den,dim=1,dtype=torch.float64)
    normalization=torch.logsumexp(den,dim=1)
    tops=torch.argsort(z,dim=1,descending=True,stable=True)[:,:10]
    peak=z.gather(1,tops[:,:1])
    cutoff=z.gather(1,tops[:,9:10])
    selected=torch.tensor(ids,device=z.device,dtype=torch.long).expand(z.shape[0],-1)
    keys=torch.cat((selected,tops),dim=1)
    values=z.gather(1,keys).tolist()
    probs=prob.gather(1,keys).tolist()
    extra=torch.stack((normalization,prob.sum(1),(z==peak).sum(1).float(),
                       (z>=cutoff).sum(1).float()),dim=1).tolist()
    result=[]
    for v,p,t,(lz,total,n1,n10) in zip(values,probs,tops.tolist(),extra,strict=True):
        assert abs(total-1.)<1e-9
        result.append(dict(logits=v[:-10],probs=p[:-10],logsumexp=lz,prob_sum=total,
            top_ids=t,top_logits=v[-10:],top_probs=p[-10:],top_ties=int(n1),at_or_above_tenth=int(n10)))
    return result


def predict(net,p,s,batch,pad,ids,device="cuda"):
    """Intercept only the output of natural_probe.predict, leaving its original inputs intact."""
    captured=[]
    def call(**kwargs):
        assert kwargs["logits_to_keep"]==1 and kwargs["use_cache"] is False
        assert kwargs["past_key_values"] is None
        out=net(**kwargs)
        assert out.logits.shape==(len(batch),1,VOCAB)
        captured.append(out.logits[:,-1])
        return out
    previous=n.predict(call,p,s,batch,"full",device,pad)
    raw,=captured
    records=compact(raw,ids)
    assert [r["logits"][:2] for r in records]==previous
    return records,str(raw.dtype)


def run(a):
    import torch
    from transformers import AutoTokenizer, __version__ as tv
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from scripts.experiments.study_cards import content_opsd as op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    start=time.time()
    a.out.mkdir(parents=True,exist_ok=False)
    assert __debug__ and os.environ["AUTO_POWEROFF"]=="0" and torch.cuda.is_bf16_supported()
    pin=Path("family_pin.json")
    assert n.digest(pin)==a.sha
    spec=json.loads(pin.read_text(encoding="utf8"))
    assert all(n.digest(Path(k))==h for k,h in spec["files"].items())
    assert spec["files"]["fit.jsonl"]==n.FIT and spec["files"]["dev.jsonl"]==d.DEV
    weights=json.loads(Path("manifest.json").read_text(encoding="utf8"))
    assert set(weights)==set(d.ARMS) and weights["S"]["sha"]==n.WEIGHT
    assert len({x["sha"] for x in weights.values()})==6
    runs=Path.home()/"opsd-bupt"/"runs"
    paths={a:d.check_disk(runs,a,weights[a]) for a in d.ARMS}
    assert n.bind(op.verified_base(Path("."),a.base))==n.PIN
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    assert len(tok)==TOKENIZER and tok.eos_token_id==151645
    def decode(i):
        if i>=TOKENIZER:
            return f"<reserved:{i}>"
        return tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    names=spec["labels"]
    assert len(names)==83 and [(r["id"],r["text"]) for r in names[:len(CORE)]]==CORE
    assert all(decode(r["id"])==r["text"] for r in names)
    ids=[x["id"] for x in names]
    assert len(set(ids))==len(ids)
    data,links=plans(n.rows(Path("fit.jsonl")),n.rows(Path("dev.jsonl")),
                     lambda c:op.ids(tok,c),lambda t:tok.encode(t,add_special_tokens=False))
    assert n.bind(data)==spec["tokens"]
    n.write(a.out/"tokens.json",data)
    n.write(a.out/"labels.json",names)
    torch.manual_seed(42)
    net=op.baseline.new_student(a.base)
    reduce_mlp_peak(net,training_only=False)
    assert net.config.vocab_size==VOCAB
    checked={}
    observed=set()
    types=set()
    print("base ready",round(time.time()-start,2),flush=True)
    with (a.out/"scores.jsonl").open("x",encoding="utf8") as f:
        for arm in d.ARMS:
            saved=load_file(str(paths[arm]))
            set_peft_model_state_dict(net,saved,adapter_name="default")
            net.requires_grad_(False).eval()
            d.check_loaded(net,saved)
            # All natural teacher conditions share the unchanged S adapter.
            for task in (("natural","dev") if arm=="S" else ("dev",)):
                p,s,batches=[data[task][k] for k in ("prompts","suffixes","batches")]
                count=0
                with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
                    for j,batch in enumerate(batches):
                        records,dtype=predict(net,p,s,batch,tok.eos_token_id,ids)
                        types.add(dtype)
                        for (h,k),r in zip(batch,records,strict=True):
                            seq=p[h]+s[k]
                            refs=links[h,k] if task=="natural" else [[int(h),int(k.split(".")[1]),arm]]
                            observed.update(r["top_ids"])
                            row=dict(task=task,adapter=arm,batch=j,chat=h,suffix=k,links=refs,
                                     length=len(seq),tokens=n.bind(seq),**r)
                            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)
                            count+=1
                        f.flush()
                        if j%10==0 or j==len(batches)-1:
                            print(task,arm,j+1,len(batches),count,round(time.time()-start,2),flush=True)
                d.check_loaded(net,saved)
                assert count==(1734 if task=="natural" else 524)
                checked[task+"_"+arm]=dict(sha=weights[arm]["sha"],rows=count,unchanged=True)
            d.check_disk(runs,arm,weights[arm])
    n.write(a.out/"top_labels.json",{str(i):decode(i) for i in sorted(observed)})
    n.write(a.out/"done.json",dict(students=dict(natural=128,dev=140),events=dict(natural=450,dev=522),
        scored=4932,rows=4878,controls=12,empty=[21,116],natural=n.ARMS,dev=d.ARMS,base=n.BASE,
        parent=n.WEIGHT,fit=n.FIT,public=d.DEV,labels=names,vocab=VOCAB,tokenizer=TOKENIZER,
        signature=a.sha,checks=checked,api=0,updates=0,frozen=True,seed=42,mode="full",normalization="float64",
        peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start,transformers=tv,
        torch=torch.__version__,gpu=torch.cuda.get_device_name(),dtypes=sorted(types),
        script=n.digest(Path(__file__)),files={k:n.digest(a.out/k) for k in
            ("scores.jsonl","tokens.json","labels.json","top_labels.json")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--sha",required=True)
    run(parser.parse_args())
