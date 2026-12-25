"""Run 4 raw-to-prompt cases on host, then exercise the exact deployment writer on a BUPT GPU."""
import sys
from .common import *
from .deploy import verify_release, serve
from ..history_retrieval420.teaching import Harness
from ..history_retrieval420.live import cc

def run(out,port,tag):
    bind(port)
    pkg=V/"release01/SFT420-teaching-v4"
    pin=verify_release(pkg)
    h=Harness(pkg/"bundle")
    public={r["sample_id"]:cc.unpack(r) for r in rows(B/"live_harness_20261222_r1/pool01/public.jsonl")}
    if tag=="v4_public":
        ad=V4/"adapter"
        answers=R/"v4read01/public.jsonl"
        assert pin["sha256"]==V4_SHA
    else:
        assert tag.startswith("v4cycle") or tag.startswith("mix")
        base=R/(tag+"_formal")
        v=read(base/"verified.json")
        ad=base/"result/adapter"
        answers=base/"result/responses.jsonl"
        assert sha(answers)==v["outputs"]
        pin.update(sha256=v["adapter"],deterministic=True)
    assert pin["sha256"]==sha(ad/"adapter_model.safetensors")
    all_y=rows(answers)
    assert len(all_y)==140
    ids=[0,1,2,max(range(3,140),key=lambda j:len(all_y[j]["tokens"]))]
    selected=[all_y[i] for i in ids]
    inputs=[]
    for y in selected:
        q,hist=public[y["id"]]
        assert len(hist)==199
        z=serve(h,None,dict(sample_id=y["id"],question_info=q,history_info=hist))
        assert prompt(z["public"])==y["prompt"] and z["prediction"]==y["prediction"]
        inputs.append(dict(id=y["id"],public=z["public"]))
    save(out/"input.jsonl",inputs)
    dump(out/"pin.json",pin)
    dump(out/"plan.json",dict(tag=tag,indices=[j+1 for j in ids],source=sha(answers),port=port))
    files={name:SRC/name for name in ("model_io.py","deploy.py","writer_smoke.py","base_verification.json")}
    files.update({name:out/name for name in ["pin.json","input.jsonl"]})
    cmd=ENV+f"{gpu.PY} -B -u writer_smoke.py {gpu.BASE} {remote(ad)}"
    where=gpu.launch(port,out.name+"_gpu",files,cmd)
    results=rows(where/"answers.jsonl")
    assert len(results)==4
    check=[]
    for x,y in zip(results,selected,strict=True):
        assert x["id"]==y["id"]
        check.append(dict(id=x["id"],exact=x["ids"]==y["tokens"] and x["content"]==y["content"],
                          size=len(x["ids"]),status=x["status"]))
    dump(out/"result.json",check)
    assert all(x["exact"] and x["status"]=="complete" for x in check)
    dump(out/"verified.json",dict(tag=tag,count=4,prompt=4,exact=4,updates=0,judge=0,
        protocol=pin["protocol"],adapter=pin["sha256"],returned=sha(where/"answers.jsonl")))
if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
