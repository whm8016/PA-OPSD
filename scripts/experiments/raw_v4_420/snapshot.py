"""Save the unmodified interrupted directory under an independent archive."""
import sys,tarfile
from .first import setup
from .series import retry_transport
from ..sft_foundation23.common import *
PIN="8cb3ddcdbd5df5fe663bad4e8e686acbcd2b118b9f6ea101cdb03270f4670bf0"
def main(out,port,access):
    root=out.parent
    setup(root,port,access)
    ssh,scp=retry_transport(gpu.transit)(port)
    digest=sha(root/"e4_formal/input.tgz")
    where=gpu.FOLDER+"/"+out.name
    dump(out/"config.json",dict(port=port,current=gpu.device(port),original=read(root/"e4_formal/config.json")["uuid"],input=digest,entry=sha(Path(__file__))))
    res=ssh(f"""set -eu
umask 077
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{gpu.device(port)}"
cd {gpu.FOLDER}/e4_formal
echo '{digest}  input.tgz' | sha256sum -c -
echo '{PIN}  result/adapter/adapter_model.safetensors' | sha256sum -c -
test -f exitcode
mkdir ../{out.name}
tar czf ../{out.name}/saved.tgz result job.log exitcode
sha256sum ../{out.name}/saved.tgz""")
    print(res,flush=True)
    (out/"remote.txt").write_text(res,encoding="utf8")
    scp(gpu.host+":"+where+"/saved.tgz",out/"saved.tgz")
    assert sha(out/"saved.tgz")==res.splitlines()[-1].split()[0]
    with tarfile.open(out/"saved.tgz") as tar:
        assert all(t.name.split("/")[0] in ("result","job.log","exitcode") and (t.isdir() or t.isfile()) for t in tar)
        tar.extractall(out,filter="data")
    p=out/"result"
    assert sha(p/"adapter/adapter_model.safetensors")==read(p/"training.json")["saved"]==PIN
    assert len(rows(p/"steps.jsonl"))==105 and len(rows(p/"rollouts.jsonl"))==420
    a=rows(p/"responses.jsonl")
    print("saved",len(a),flush=True)
    dev=rows(root/"pack02/V4/dev.jsonl")
    for x,y in zip(a,dev[:len(a)],strict=True):
        assert all(x[k]==y[k] for k in ["id","prediction","prompt"])
        assert engine().decode(x["tokens"],skip_special_tokens=True)==x["content"]
        assert x["stopped"]==(x["tokens"][-1] in EOS) and (x["stopped"] or len(x["tokens"])==384)
    dump(out/"verified.json",dict(adapter=PIN,n=len(a),archive=sha(out/"saved.tgz"),files={f.relative_to(p).as_posix():sha(f) for f in p.rglob("*") if f.is_file()}))
if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
