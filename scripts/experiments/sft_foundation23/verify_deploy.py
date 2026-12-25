"""Replay 140 verified completions from raw histories, keep all inference checks."""
from .common import *
from .deploy import serve,verify_release
from ..history_retrieval420.teaching import Harness
from ..history_retrieval420.live import cc
from collections import Counter
import sys

def main(out,package,responses):
    pin=verify_release(package)
    raw={x["sample_id"]:cc.unpack(x) for x in rows(B/"live_harness_20261222_r1/pool01/public.jsonl")}
    h=Harness(package/"bundle")
    assert h.protocol==pin["protocol"]
    ref=rows(V/"pack01/v4/dev.jsonl")
    new=rows(responses)
    assert len(new)==len(ref)==140
    full=[]
    diag=Counter()
    labels=gold()
    for x,y in zip(ref,new,strict=True):
        key=x["id"]
        current,history=raw[key]
        r=dict(sample_id=key,question_info=current,history_info=history)
        assert len(history)==199 and key==y["id"]
        def replay(public,limit):
            assert public==x["public"] and prompt(public)==y["prompt"]
            assert engine().decode(y["tokens"],skip_special_tokens=True)==y["content"]
            return dict(ids=y["tokens"],limit=limit,content=y["content"],prompt_tokens=len(y["prompt"]))
        replay.protocol=h.protocol
        result=serve(h,replay,r)
        assert result["diagnosis"]==x["prediction"]==y["prediction"]
        assert result["status"]==("complete" if y["stopped"] and y["content"].strip() else "truncated")
        diag[(labels[key]["diagnosis"],result["diagnosis"])]+=1
        full.append(result)
    save(out/"replay.jsonl",full)
    classes=sorted(set(k[0] for k in diag))
    dump(out/"verified.json",dict(n=len(full),adapter=pin["sha256"],protocol=h.protocol,source=sha(responses),
         calls=0,complete=sum(x["status"]=="complete" for x in full),correct=sum(diag[x,x] for x in classes),
         matrix=[[diag[x,z] for z in classes] for x in classes],labels=classes))
if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
