"""Pin the input layer of the SFT study. No edits to the default harness or official rows."""
import sys
from collections import Counter
from .common import *
from .deploy import verify_release
from ..history_retrieval420.teaching import Harness

RANK=B/"harness_rank_20261223_r1"
FORWARD=B/"harness_forward140_20261223_r1"
REFERENCE=V/"release01/SFT420-teaching-v4"
PROTOCOL="956f562394cc465074d133d8a5f17b3832b39574944c9dca4fc7221b60929d30"

def compare(arm,split,raw,targets,protocol,folds):
    n=420 if arm=="V4" and split=="train" else 128 if split=="train" else 140
    assert len(targets)==len({x["id"] for x in targets})==n
    facts=[]
    for y in targets:
        x=raw[y["id"]]
        assert x["protocol"]==protocol and x["public"]==y["public"] and x["prediction"]==y["prediction"]
        assert prompt(x["public"])==y["prompt"]
        if split=="train":
            assert x["fold"] in folds
        else:
            assert set(y)=={"id","prediction","public","prompt"}
        facts.append(dict(id=x["id"],protocol=protocol,split=split,arm=arm,prediction=x["prediction"],
                         strategy=x["strategy"],positions=x["positions"],fold=x.get("fold"),prompt_tokens=len(y["prompt"])))
    return facts

def main(out):
    bundle=RANK/"final02/bundle"
    pin=verify_release(REFERENCE)
    config=read(FORWARD/"freeze01/config.json")
    assert Harness(bundle).protocol==PROTOCOL==pin["protocol"]==config["new"]
    assert pin["sha256"]==V4_SHA
    files={k.name:sha(k) for k in bundle.glob("*") if k.is_file()}
    assert files=={k.name:sha(k) for k in (REFERENCE/"bundle").glob("*") if k.is_file()}
    raw={}
    for split in ("train","dev"):
        raw[split]={x["id"]:x for x in rows(RANK/"final02"/(split+".jsonl"))}
    assert len(raw["train"])==420 and len(raw["dev"])==140 and not raw["train"].keys()&raw["dev"].keys()
    fold=Counter(x["fold"] for x in raw["train"].values())
    assert len(fold)==5
    all_facts=[];paths={}
    for arm in ["V4","M"]:
        for split in ("train","dev"):
            path=dataset(arm)/(split+".jsonl")
            assert sha(path)==read(path.parent.parent/"verified.json")[arm]["hashes"][path.name]
            paths[path.as_posix()]=sha(path)
            checked=compare(arm,split,raw[split],rows(path),PROTOCOL,fold)
            all_facts.extend(checked)
    assert sha(dataset("V4")/"dev.jsonl")==sha(dataset("M")/"dev.jsonl")
    original={z["id"]:z for z in rows(RANK/"final_audit01/sft420.jsonl")}
    assert all(original[z["id"]]["content"]==z["content"] for z in rows(dataset("V4")/"train.jsonl"))
    ref=rows(FORWARD/"freeze01/local.jsonl")
    for x,t in zip(ref,rows(dataset("V4")/"dev.jsonl"),strict=True):
        assert x["id"]==t["id"] and x["arms"]["new"]["prompt"]==t["prompt"]
    replay=read(R/"replay02/verified.json")
    assert replay["n"]==replay["complete"]==140 and replay["protocol"]==PROTOCOL
    save(out/"inputs.jsonl",all_facts)
    saved=dict(profile="teaching-v4",protocol=PROTOCOL,bundle=files,paths=paths,n_train=420,n_dev=140,
               dev_from_raw=140,fold=fold,panel=128,initial=pin["sha256"],same_inputs_as_forward_new=True,
               old_compatibility_arm=config["old"],external_diagnosis_correct=replay["correct"],dev_cap=384,
               code=sha(Path(__file__)),checks=sha(out/"inputs.jsonl"),changed_global_default=False)
    dump(out/"verified.json",saved)
    print(saved)
if __name__=="__main__":main(Path(sys.argv[1]))
