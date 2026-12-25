"""Public-only teaching-v4 interface. Never return unfinished text as a completed reply."""
from pathlib import Path
import argparse
import hashlib
import json

EOS={151643,151645}
LIMIT=384
RECOVER=768

def signed(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def verify_release(package):
    index=json.loads((package/"checksums.json").read_text("utf8"))
    needed={"adapter/adapter_model.safetensors","adapter/adapter_config.json","adapter/harness.json",
            "bundle/binding.json","bundle/guard.json","bundle/paths.json","bundle/model.joblib","bundle/diagnosis.joblib"}
    if not needed.issubset(index):
        raise ValueError("Incomplete inference manifest")
    for item,expected in index.items():
        path=(package/item).resolve()
        if not path.is_relative_to(package.resolve()) or signed(path)!=expected:
            raise ValueError("Mismatch in release: "+item)
    info=json.loads((package/"adapter/harness.json").read_text("utf8"))
    if info["sha256"]!=signed(package/"adapter/adapter_model.safetensors"):
        raise ValueError("Adapter pin mismatch")
    if info["protocol"]!=signed(package/"bundle/binding.json"):
        raise ValueError("Harness protocol mismatch")
    from .model_io import BASE_REVISION
    if info["base"]!=BASE_REVISION:
        raise ValueError("Unexpected base revision")
    return info

def classify(ids,cap):
    if not ids or len(ids)>cap or set(ids[:-1]) & EOS:
        raise ValueError("Unexpected response token sequence")
    if ids[-1] in EOS:
        return "eos"
    if len(ids)==cap:
        return "length"
    raise ValueError("Unexpected end without EOS or length limit")

def complete(writer,public,allow_retry=False):
    attempts=[]
    first=None
    for cap in ([LIMIT,RECOVER] if allow_retry else [LIMIT]):
        raw=writer(public,limit=cap)
        ids=raw["ids"]
        if raw["limit"]!=cap or raw["prompt_tokens"]+cap>32768:
            raise ValueError("Context budget mismatch")
        reason=classify(ids,cap)
        if first is not None and ids[:len(first)]!=first:
            raise ValueError("Greedy replay diverged")
        attempts.append(dict(cap=cap,n=len(ids),stop=reason))
        if reason=="eos" and raw["content"].strip():
            return dict(status="complete",content=raw["content"],ids=ids,attempts=attempts)
        if reason=="eos":
            break
        first=ids[:]
    return dict(status="empty" if reason=="eos" else "truncated",content=None,
                unfinished=raw["content"],ids=ids,attempts=attempts)

def serve(harness,writer,row,allow_retry=False):
    if (not isinstance(row,dict) or not {"question_info","history_info"} <= set(row)
            or not set(row)<= {"question_info","history_info","uid","sample_id"}):
        raise ValueError("Only public question, ordered history and identifiers are permitted")
    request=harness.predict(row)
    if writer is None:
        return request
    if getattr(writer,"protocol",None)!=harness.protocol:
        raise ValueError("Wrong public profile")
    result=complete(writer,request["public"],allow_retry)
    out=dict(id=request["id"],protocol=harness.protocol,diagnosis=request["prediction"],
             strategy=request["strategy"],positions=request["positions"],**result)
    if result["status"]=="complete":
        out["checks"]=harness.check(row,dict(request,content=result["content"]))["checks"]
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("package","input","output","base"):
        parser.add_argument("--"+k,type=Path,required=k!="base")
    parser.add_argument("--retry-truncated",action="store_true",help="Live only. Log both attempts.")
    a=parser.parse_args()
    info=verify_release(a.package)
    from ..history_retrieval420.teaching import Harness
    h=Harness(a.package/"bundle")
    if h.protocol!=info["protocol"]:
        raise ValueError("Harness mismatch")
    answer=None
    if a.base:
        from .model_io import writer
        answer=writer(a.base,a.package/"adapter",info)
    with a.input.open(encoding="utf8") as src,a.output.open("x",encoding="utf8") as dst:
        for line in src:
            out=serve(h,answer,json.loads(line),a.retry_truncated)
            print(json.dumps(out,ensure_ascii=False),file=dst,flush=True)

if __name__=="__main__":
    main()
