"""Retrieve completed archives after a transport timeout. Never resubmit."""
from ..v4_opsd128.dispatch import init, gpu, sha, read, dump, rows, Path, sys, shutil
from . import train
import tarfile


def main(out,port,arm):
    root,uuid=init(out,port)
    assert read(root/"access02/status.json")[str(port)]["device"]==uuid
    label=arm+("_short" if arm=="B" else "_full")
    old=root/(label+"01_gpu")
    assert out.name in (label+"03",label+"04") and arm in ("A","R","B")
    assert (old/"progress.log").read_text().strip().endswith("DONE 0")
    assert (root/(label+"01")/"exit.txt").read_text().strip()=="1"
    src=root/(label+"01")/"payload"
    meta=read(old/"config.json")
    assert meta["uuid"]==uuid and meta["port"]==port
    assert meta["files"]=={f.name:sha(f) for f in src.iterdir()}
    job=root/(out.name+"_gpu")
    job.mkdir()
    ssh,scp=gpu.transit(port)
    where=gpu.FOLDER+"/"+old.name
    log=ssh(f"""set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
cd {where}
test "$(cat exitcode)" = "0"
echo '{sha(old/"input.tgz")}  input.tgz' | sha256sum -c -
sha256sum -c checksum
tail -c 24000 job.log
cat checksum""")
    (job/"remote.log").write_text(log,encoding="utf8")
    check,name=log.splitlines()[-1].split()
    assert name=="return.tgz" and len(check)==64
    print("verified remote completion",old.name,check,flush=True)
    local=(old if arm=='B' else root/(label+'02_gpu'))/'return.tgz'
    if local.exists() and sha(local)==check:
        print('prior complete download reused',local,flush=True)
        shutil.copyfile(local,job/"return.tgz")
    else:
        scp(gpu.host+":"+where+"/return.tgz",job/"return.tgz")
    assert sha(job/"return.tgz")==check
    with tarfile.open(job/"return.tgz") as tar:
        assert all((job/m.name).resolve().is_relative_to((job/"result").resolve()) for m in tar)
        tar.extractall(job,filter="data")
    dump(job/"transfer.json",dict(sha=check,port=port))
    for name in ["config.json","progress.log","run.sh","input.tgz"]:shutil.copyfile(old/name,job/name)
    shutil.copytree(src,job/"payload")
    dump(job/"origin.json",dict(remote=where,transfer_only=True,hash=sha(old/"input.tgz")))
    v=train.verify(job)
    if arm=="B":
        assert (v["fit"],v["steps"],v["dev"])==(4,1,4)
    else:
        short=root/(arm+"_short01_gpu")
        assert v["step1"]==read(short/"verified.json")["step1"]
        assert rows(job/"result/rollouts.jsonl")[:4]==rows(short/"result/rollouts.jsonl")
        assert (v["fit"],v["steps"],v["dev"])==(128,32,140)
    dump(out/"verified.json",v)
    dump(old/"failure_recovery.json",dict(failed=True,replacement=job.name,proof=sha(job/"verified.json"),failure="transport only"))
    print(arm, v["eos"],v["empty"],v["truncated"])


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
