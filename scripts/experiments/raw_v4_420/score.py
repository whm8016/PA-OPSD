"""Only first and fourth round, one append-only 300-request ledger including retries."""
import sys,time,os
from ..sft_foundation23.common import *
from ..sft_foundation23 import grade
from ..dk_teacher128.grade import execute
from ..sft_foundation23.grade_fourth import probe

def source(root,tag):
    assert tag in ("e1","e4")
    job=root/(tag+"_formal")
    f=job/("result/generate/responses.jsonl" if tag=="e1" else "result/responses.jsonl")
    assert sha(f)==read(job/"verified.json")["outputs"]
    public=rows(dataset("V4")/"dev.jsonl")
    recs=rows(f)
    assert len(recs)==140 and len({x["id"] for x in recs})==140
    for r,x in zip(recs,public,strict=True):
        assert all(r[k]==x[k] for k in ("id","prediction","prompt"))
        assert r["content"]==engine().decode(r["tokens"],skip_special_tokens=True)
    return f

def main(out,tags,wait_for="series01"):
    root=out.parent
    grade.CAP=300
    grade.LEDGER=root/"content01"
    grade.source=lambda tag:source(root,tag)
    assert os.environ.get("OPSD_EVAL_PROVIDER","bupt")=="bupt"
    dump(out/"config.json",dict(tags=tags,cap=300,retries=20,script=sha(Path(__file__)),scorer=sha(Path(grade.__file__))))
    for tag in tags:
        assert tag in ("e1","e4")
        stage=root/("queue01" if tag=="e1" else wait_for)
        while not (root/(tag+"_formal/verified.json")).exists():
            assert not (stage/"exit.txt").exists(), "No valid GPU output"
            time.sleep(20)
        if tag=="e1":
            while not (stage/"exit.txt").exists():time.sleep(5)
            assert (stage/"exit.txt").read_text().strip()=="0"
        d=out/tag
        d.mkdir()
        source(root,tag)
        probe()
        grade.main(d,[tag],executor=lambda directory,cap,_,fn:execute(directory,cap,20,fn))
    dump(out/"verified.json",dict(tags=tags,budget=grade.budget(grade.LEDGER/"calls")))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("tags",nargs="+")
    parser.add_argument("--wait-for",default="series01")
    args=parser.parse_args()
    main(args.out,args.tags,args.wait_for)
