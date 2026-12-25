"""Isolated V4 continuation using the same validated trainer, seeds, and frozen CE check."""
from ..sft_foundation23.common import *
from ..sft_foundation23 import rounds, measure
from .first import setup
import sys,time

def retry_transport(original):
    def factory(port):
        ssh,scp=original(port)
        def retry(fn,*args):
            for delay in [3,8,18,30,50,0]:
                try:return fn(*args)
                except RuntimeError as exc:
                    msg=str(exc).lower()
                    if not delay or not any(k in msg for k in ("connection closed by","connection timed out","connection reset","kex_exchange_identification","banner exchange")): raise
                    print("transport retry",delay,exc,flush=True)
                    time.sleep(delay)
        def run(cmd):
            # No resubmission if SSH was lost after starting the remote job.
            if "nohup bash" not in cmd:return retry(ssh,cmd)
            where=cmd.split("cd ",1)[1].split(";")[0]
            modified=cmd.replace("nohup bash run.sh", "test ! -f job.log || exit 0; nohup bash run.sh")
            assert where.startswith(gpu.FOLDER+"/")
            return retry(ssh,modified)
        return run,lambda src,dst:retry(scp,src,dst)
    return factory

def run(out,port,access,first):
    root=out.parent
    setup(root,port,access)
    gpu.transit=retry_transport(gpu.transit)
    for module in (rounds,measure):
        module.R=root
        module.dataset=lambda variant:root/"pack02/V4"
    rounds.bind=lambda p:gpu.device(p)
    expected=read(R/"v4cycle02e2_formal/config.json")["files"]
    assert sha(rounds.trainer("V4"))==expected["train.py"]
    assert sha(SRC/"evaluate.py")==expected["evaluate.py"]
    dump(out/"config.json",dict(port=port,device=gpu.device(port),files=expected,script=sha(Path(__file__)),rounds=[1,2,3,4],compare="unclean V4 vs clean V4"))
    while not (root/first/"exit.txt").exists():time.sleep(12)
    assert (root/first/"exit.txt").read_text().strip()=="0"
    prev=root/"e1_formal/result"
    init=read(root/first/"verified.json")
    assert init==read(prev.parent/"verified.json") and init["updates"]==105
    for phase in ("probe","val"):
        d=root/("e1_"+phase)
        d.mkdir()
        met=measure.measure(d,port,"V4",prev/"adapter",phase=="probe")
        assert met["adapter"]==init["adapter"] and met["frozen"]
    stages=["e1_val"]
    dump(out/"status.json",dict(complete=stages,epoch=1))
    for epoch in range(2,5):
        stage=root/f"e{epoch}"
        stage.mkdir()
        rounds.run(stage,"V4",port,root/stages[-1],prev,"both")
        prev=root/(stage.name+"_formal/result")
        ans=read(stage/"verified.json")
        assert ans["train_receipt"]["tokens"]==71794 and ans["train_receipt"]["updates"]==105
        stages.append(stage.name)
        dump(out/"status.json",dict(complete=stages,epoch=epoch))
    dump(out/"verified.json",dict(complete=stages,dev=[read(root/name/"verified.json")["dev"]["loss"] for name in stages],train=[read(root/name/"verified.json")["train"]["loss"] for name in stages]))
if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
