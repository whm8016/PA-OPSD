"""Final local reconciliation of receipts, checksums, counts and bundle boundaries."""
import ast, tarfile, sys
from pathlib import Path
from .prepare import read,sha,save


def main(p):
    ledger={}
    for l in (p/"access.log").read_text("utf8").splitlines():
        if " get ['" in l:
            a,h=ast.literal_eval(l.split(" get ")[1])
            assert a not in ledger
            ledger[a]=h
    stages={t.stem for t in p.glob("*.tgz")}
    assert set(ledger)==stages and len(stages)==19
    runs={}
    steps=[]
    for stage in sorted(stages):
        out=p/("eval01_short" if stage=="eval01" else stage)
        assert (out/"exitcode").read_text().strip()=="0"
        cfg=read(out/"result/config.json")
        assert cfg["pin"]["base_revision"]=="a09a35458c702b33eeacc393d103063234e8bc28"
        assert read(out/"result/binding.json")["labels"]==[28726,32664]
        tar=p/(stage+".tar")
        assert sha(tar)==ledger[stage]
        with tarfile.open(p/(stage+".tgz")) as source:
            assert all(Path(k).name not in ["keys.json","bridge.py","bridge_keys.json","eval01_stepkey.json"] for k in source.getnames())
            import hashlib
            assert hashlib.sha256(source.extractfile("panel/manifest.json").read()).hexdigest()==cfg["data"]
        r=dict(archive=ledger[stage],data=cfg["data"],result=sha(out/"result/receipt.json"))
        if (out/"audit.json").exists():
            z=list(read(out/"audit.json")["runs"].values())
            r["steps"]=sum(x["steps"] for x in z)
            if stage not in ["smoke01","plain01"]:
                steps.extend(z)
        runs[stage]=r
    totals=dict(count=len(steps),steps=sum(x["steps"] for x in steps),
                grad_min=min(x["norm_min"] for x in steps),grad_max=max(x["norm_max"] for x in steps),
                delta_min=min(x["effective_l2"] for x in steps),delta_max=max(x["effective_l2"] for x in steps))
    assert totals["count"]==43 and totals["steps"]==1032
    print(totals)
    save(p/"verified.json",dict(runs=runs,totals=totals))


if __name__=="__main__":
    main(Path(sys.argv[1]))
