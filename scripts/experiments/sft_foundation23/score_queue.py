"""Sequentially score completed jobs from this one SFT study. No retraining."""
from pathlib import Path
import sys,time
from .grade import main as grade, budget, LEDGER
from .common import R,dump,read

def run(out,tags):
    pending=list(tags)
    done=[]
    deadline=time.monotonic()+6*3600
    dump(out/"plan.json",dict(tags=tags,task_limit=1000,calls=budget(LEDGER/"calls")))
    while pending and time.monotonic()<deadline:
        for tag in pending[:]:
            if not (R/(tag+"_formal/verified.json")).exists():
                if tag.endswith("e4") and (R/tag[:-2]/"verified.json").exists() and tag not in read(R/tag[:-2]/"verified.json")["complete"]:
                    pending.remove(tag)
                    print("stopped by predeclared rule",tag)
                continue
            d=out/tag
            d.mkdir()
            grade(d,[tag])
            done.append(tag);pending.remove(tag)
            dump(out/"status.json",dict(pending=pending,done=done,calls=budget(LEDGER/"calls")))
        if pending:
            time.sleep(35)
    if pending:raise TimeoutError(pending)
    dump(out/"verified.json",dict(done=done,calls=budget(LEDGER/"calls")))
if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2:])
