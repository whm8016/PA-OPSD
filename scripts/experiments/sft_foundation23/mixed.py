"""Additional 128-person teaching-v4 continuation; use a card only after its main jobs are verified."""
import sys,time
from .common import *
from .rounds import run
from .measure import measure

def main(out,series):
    assert read(R/"transfer01/verified.json")["M"]["tokens"]==20067
    assert sha(V4/"adapter/adapter_model.safetensors")==V4_SHA
    until=time.monotonic()+6*3600
    while True:
        for stage,port in series:
            if (R/stage/"verified.json").exists():
                break
        else:
            if all((R/s/"exit.txt").exists() for s,_ in series) or time.monotonic()>until:
                raise RuntimeError("Awaiting verified main training results")
            time.sleep(20)
            continue
        break
    print("after",stage,"port",port,flush=True)
    bind(port)
    dump(out/"plan.json",dict(after=stage,port=port,variant="M",pin=V4_SHA,preflight=sha(R/"transfer01/verified.json")))
    for label in ("probe","initial"):
        folder=R/(out.name+"_"+label)
        folder.mkdir()
        m=measure(folder,port,"M",V4/"adapter",label=="probe")
    assert abs(m["dev"]["loss"]-read(R/"v4val01/verified.json")["dev"]["loss"])<1e-5
    run(out,"M",port,folder,V4,"both")
if __name__=="__main__":
    main(Path(sys.argv[1]),[(s.split(",")[0],int(s.split(",")[1])) for s in sys.argv[2:]])
