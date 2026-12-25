"""Headless launcher. Freeze six adapter signatures before touching the GPU lane."""
from pathlib import Path
import re
import sys
from .dispatch import init,B,SRC,HERE,ENV,gpu,read,sha,dump
from . import dev_readout as d
from .dev_readout import n

DEV=B/"teaching_v4_sft420_20261223_r1/pack01/v4/dev.jsonl"
INITIAL="ae38c2db91ce7db8cde62c5d0c1aed9e5f1fc2cb8a8f25ed932ab5fddb2aa3e6"
TRACES={"traceAE01":"b377195e0eb486fd1fd04070eb4af84a2975d9ed450c4345e7f5d2332a853069",
        "traceCB01":"c6203e33c7867439773bc644d9cc7c613306fefd2ba7a1aacf7ea9108014f60e",
        "traceD01":"7e8c0f4cbcaf088269addcddd405620b4b43a8314e1674ba5d102ce7da53da47"}


def signature(root,arm):
    assert root.name==d.RUN and arm in d.ARMS
    if arm=="S":
        entry=dict(relative=d.PARENT,sha=n.WEIGHT,config=n.CONFIG)
        d.check_disk(B,arm,entry)
        return entry
    tag="traceAE01" if arm in "AE" else "traceCB01" if arm in "CB" else "traceD01"
    trace=root/tag
    ref=trace/"verified.json"
    digest=sha(ref)
    assert digest==TRACES[tag]
    x=read(ref)[arm]
    assert x==read(trace/arm/"verified.json") and x["arm"]==arm
    assert x["teacher"]==n.WEIGHT and x["initial"]==INITIAL!=x["final"]
    assert x["n"]==128 and x["steps"]==32 and x["first_step_replayed"]
    assert x["teacher_checks"]==(0 if arm=="A" else 32)
    remote=(trace/arm/"remote.txt").read_text(encoding="utf8").splitlines()
    assert remote[0]=="input.tgz: OK"
    assert x["hashes"]=={line.split()[1]:line.split()[0] for line in remote[1:]}
    key="adapter/"+d.WEIGHT_FILE
    weight=x["hashes"][key]
    assert re.fullmatch("[a-f0-9]{64}",weight)
    assert sha(trace/arm/"reload.jsonl")==x["hashes"]["reload.jsonl"]
    reload,=n.rows(trace/arm/"reload.jsonl")
    assert reload["fingerprint"]["weights_sha256"]==x["final"] and reload["logits_equal"]
    assert reload["erased_and_restored"]
    entry=dict(relative=d.relative(arm),sha=weight,config=d.CONFIG,trace=tag,
               receipt=digest,fingerprint=x["final"])
    if (B/entry["relative"]/d.WEIGHT_FILE).is_file():
        d.check_disk(B,arm,entry)
    return entry


def manifest(root):
    weights={a:signature(root,a) for a in d.ARMS}
    assert len({x["sha"] for x in weights.values()})==6
    return weights


def public_files(root):
    assert sha(DEV)==d.DEV
    dev=n.rows(DEV)
    d.inventory(dev)
    # The formal jobs re-serialize the same objects with different whitespace.
    ref=root/"A_full01_gpu/payload/dev.jsonl"
    assert n.rows(ref)==dev
    assert all(read(root/(a+"_full01_gpu/config.json"))["files"]["dev.jsonl"]==sha(ref)
               for a in d.ARMS[1:])
    pkg=B/"teachcheck_20261221_r1/c_full01/payload/code.zip"
    assert sha(pkg)==read(pkg.parent/"bind.json")["sha"]["code.zip"]
    files={"dev.jsonl":DEV,"code.zip":pkg,"base_verification.json":SRC/"base_verification.json",
           "probe.py":HERE/"probe.py","natural_probe.py":HERE/"natural_probe.py",
           "dev_readout.py":HERE/"dev_readout.py"}
    previous=read(root/"natural01_gpu/config.json")["files"]
    assert all(sha(files[k])==previous[k] for k in ("code.zip","base_verification.json",
                                                    "probe.py","natural_probe.py"))
    return files


def launch(out,port):
    assert __debug__
    root,uuid=init(out,port)
    assert read(root/"access02/status.json")[str(port)]["device"]==uuid
    files=public_files(root)
    weights=manifest(root)
    n.write(out/"manifest.json",weights)
    files["manifest.json"]=out/"manifest.json"
    hashes={k:sha(p) for k,p in files.items()}
    dump(out/"plan.json",dict(port=port,uuid=uuid,files=hashes,parent=n.WEIGHT,
        weights=weights,entry=sha(Path(__file__)),students=140,events=522,arms=d.ARMS,
        mode="full",batch=8,updates=0,api=0))
    cmd=f"""{gpu.PY} -B -m zipfile -e code.zip .
{ENV}{gpu.PY} -B -u dev_readout.py --base {gpu.BASE} --out result --sha {hashes['manifest.json']}"""
    result=gpu.launch(port,out.name+"_gpu",files,cmd)
    receipt=read(result/"done.json")
    assert receipt["parent"]==n.WEIGHT and receipt["updates"]==receipt["api"]==0
    assert receipt["scored"]==3132 and receipt["script"]==hashes["dev_readout.py"]
    assert receipt["manifest"]==hashes["manifest.json"]
    assert all(sha(result/k)==v for k,v in receipt["files"].items())
    dump(out/"received.json",receipt)


if __name__=="__main__":
    launch(Path(sys.argv[1]),int(sys.argv[2]))
