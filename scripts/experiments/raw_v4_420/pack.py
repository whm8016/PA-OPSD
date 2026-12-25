"""Rebuild only the supervised reply, keeping teaching-v4 public data frozen."""
import sys,shutil,runpy
from ..sft_foundation23.common import *
def build(out):
    raw=B/"matched420_bupt_20261215_r1"
    origin=raw/"panel01/inputs/sft420.jsonl"
    assert sha(origin)=="8e4abd5ffa92d43ebf096c43294dc808ecb62a452824e94dce02a2557800dbca"
    parent=V/"pack01/v4"
    dst=out/"init"
    dst.mkdir()
    follow=out/"V4"
    follow.mkdir()
    old=R/"pack02/V4"
    archive=read(old.parent/"verified.json")["V4"]
    for f,h in archive["hashes"].items():assert sha(old/f)==h
    pin=read(parent.parent/"verified.json")
    assert pin["code"]==sha(parent/"runner.py") and pin["manifest"]==sha(parent/"manifest.json")
    mf=read(parent/"manifest.json")
    for k,h in mf["hashes"].items():assert sha(parent/(k+".jsonl"))==h
    tr=rows(parent/"sft420.jsonl")
    dv=rows(parent/"dev.jsonl")
    ref=rows(origin)
    prev=rows(old/"train.jsonl")
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("data/models/qwen2.5-7b-instruct-a09a354",local_files_only=True)
    dev=rows(old/"dev.jsonl")
    check=rows(old/"check.jsonl")
    assert len(tr)==len(ref)==len(prev)==420 and len(dv)==len(dev)==140
    assert len({x["id"].split("||")[0] for x in tr+dv})==560
    labels=[]
    lens=[]
    for i,(x,y,t,s) in enumerate(zip(tr,ref,prev,rows(raw/"sft420/rollouts.jsonl"),strict=True)):
        assert x["id"]==y["id"]==t["id"]==s["id"]
        assert all(x[k]==t[k] for k in x) and x["content"]!=y["content"]
        x["content"]=t["content"]=y["content"]
        p=prompt(x["public"])
        target=encode(x["content"])+[151645]
        assert p==t["prompt"] and target==s["tokens"] and not set(target[:-1])&{151643,151644,151645}
        assert tok.encode(tok.apply_chat_template(x["public"],tokenize=False,add_generation_prompt=True)+x["content"]+tok.eos_token,add_special_tokens=False)==p+target
        t["target"]=target
        labels.append(dict(id=x["id"],prompt=p,target=target))
        lens.append([x["id"],len(p),len(target)])
    for x,t in zip(dv,dev,strict=True):
        assert set(x)=={"id","prediction","public"} and all(x[k]==t[k] for k in x)
        assert prompt(x["public"])==t["prompt"]
        labels.append(dict(id=x["id"],prompt=t["prompt"],target=None))
        lens.append([x["id"],len(t["prompt"]),384])
    assert sum(z[2] for z in lens[:420])==71794 and max(z[1]+z[2] for z in lens)<32768
    assert all(x["split"]=="dev" and x["prompt"]==y["prompt"] for x,y in zip(check[420:],dev,strict=True))
    save(follow/"train.jsonl",prev)
    save(follow/"check.jsonl",prev+check[420:])
    shutil.copyfile(old/"dev.jsonl",follow/"dev.jsonl")
    save(dst/"sft420.jsonl",tr)
    shutil.copyfile(parent/"dev.jsonl",dst/"dev.jsonl")
    save(dst/"tokens.jsonl",labels)
    dump(dst/"lengths.json",lens)
    mf["hashes"]["sft420"]=sha(dst/"sft420.jsonl")
    dump(dst/"manifest.json",mf)
    code=(parent/"runner.py").read_text("utf8")
    assert code.count(pin["manifest"])==code.count("seqs = generate(model, prompts, tok)")==1
    code=code.replace(pin["manifest"],sha(dst/"manifest.json")).replace('"max_new_tokens": 192','"max_new_tokens": 384')
    code=code.replace("seqs = generate(model, prompts, tok)",'''assert len(prompts)==1
            inp=torch.tensor(prompts,device="cuda",dtype=torch.long)
            answer=model.generate(inp,attention_mask=torch.ones_like(inp),max_new_tokens=384,
                                  do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
            assert torch.equal(answer[:,:inp.shape[1]],inp)
            seqs=[answer[0,inp.shape[1]:].tolist()]
            if i%5==0: print("dev",i+1,len(dev),flush=True)''')
    (dst/"runner.py").write_text(code,"utf8",newline="\n")
    entry=runpy.run_path(str(dst/"runner.py"))
    x,y=entry["load"](dst,"sft420")
    for r,z in zip(x+y,labels,strict=True):
        assert entry["tokens_for"](tok,r)==(z["prompt"],z["target"])
    cfg=dict(original=sha(origin),clean=sha(parent/"sft420.jsonl"),protocol=mf["protocol"],parent=pin["manifest"],
             seed=42,batch=4,lr=5e-5,rounds=4,steps=105,gen_batch=1,limit=384,arm="raw labels only, historical control",script=sha(Path(__file__)))
    dump(out/"config.json",cfg)
    report=dict(V4=dict(hashes={n:sha(follow/n) for n in archive["hashes"]},n_train=420),
        init={f.name:sha(f) for f in dst.iterdir()},prompts_equal=560,raw_exact=420,changed=420,student_overlap=0,
        tokens=71794,dev=140,max_target=max(t[2] for t in lens[:420]),dev_unchanged=True,clean_target=69574,api=0,gpu=False)
    dump(out/"verified.json",report)
    print(report)
if __name__=="__main__":build(Path(sys.argv[1]))
