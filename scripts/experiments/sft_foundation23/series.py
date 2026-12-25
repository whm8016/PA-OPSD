"""Bounded, sequential experiment chain. Serial per device. Stop on verification failure."""
import sys
from .common import *
from .rounds import run,trainer

def main(out,variant,port,first,initial,smoke):
    assert variant in ("V4","A")
    origin=V4 if variant=="V4" else A
    end=4 if variant=="V4" else 3
    tracked=[read(R/initial/"verified.json")]
    stages=[initial]
    tag=out.name
    effective=trainer(variant)
    dump(out/"plan.json",dict(arm=variant,port=port,start=first,end=end,previous=initial,stage=tag,
        effective_trainer=sha(effective),
        sha={x:sha(effective if x=="train.py" else SRC/x)
             for x in ["series.py","rounds.py","measure.py","train.py","evaluate.py"]}))
    for epoch in range(first,end+1):
        if epoch>first:
            # Do not let live GPU functions change their root between independent rounds.
            from ..history_retrieval420 import live_gpu as g
            g.ROOT=B/"live_harness_20261222_r1"
        if len(tracked)>=3 and all(tracked[k]["dev"]["loss"]>=tracked[k-1]["dev"]["loss"] for k in [-2,-1]) and all(
            tracked[k]["train"]["loss"]<tracked[k-1]["train"]["loss"] for k in [-2,-1]):
            print("stop after two dev regressions",flush=True)
            break
        name=tag+"e"+str(epoch)
        path=R/name
        path.mkdir()
        previous=origin if epoch==2 else R/(stages[-1]+"_formal/result")
        run(path,variant,port,R/stages[-1],previous,smoke if epoch==first else "both")
        stages.append(name)
        tracked.append(read(path/"verified.json"))
        dump(out/"status.json",dict(complete=stages,epoch=epoch))
    dump(out/"verified.json",dict(complete=stages,dev=[t["dev"]["loss"] for t in tracked],train=[t["train"]["loss"] for t in tracked]))
if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6])
