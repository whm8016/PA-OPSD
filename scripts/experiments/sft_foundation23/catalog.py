"""Read-only inventory of local jobs and their individual receipts. No network."""
import csv,sys
from collections import Counter
from .common import *

def catalog(out,targets):
    entries=[]
    for path in sorted(R.iterdir()):
        if not path.is_dir() or path==out: continue
        files={f.name:f for f in path.iterdir() if f.is_file()}
        job=read(path/"launch.json") if "launch.json" in files else {}
        if job:
            assert set(job)=={"module","args","pid","console","time"} and not job["console"]
        code=files["exit.txt"].read_text(encoding="utf-8-sig").strip() if "exit.txt" in files else ""
        if code: state="exit_zero" if code=="0" else "exit_error"
        elif "verified.json" in files: state="receipt_without_exit"
        elif job: state="no_exit_record"
        else: state="artifact"
        checks={n:sha(files[n]) for n in ["verified.json","summary.json","status.json","visible.json","launch.json",
                  "plan.json","config.json","exit.txt","run.log","published.json","rendered.json","verification.json",
                  "final_group.json","review.jsonl","checksums.json","export.json"] if n in files}
        entries.append(dict(folder=path.name,state=state,code=code,module=job.get("module",""),
           arguments=job.get("args",[]),start=job.get("time"),receipts=checks))
    for target in targets:
        f=R/target
        assert f.is_file() and f.stat().st_size>0, target
    save(out/"jobs.jsonl",entries)
    with (out/"jobs.csv").open("x",encoding="utf-8-sig",newline="") as table:
        writer=csv.writer(table)
        writer.writerow(["目录","状态","退出码","入口","参数","时间戳","文件"])
        for e in entries:
            writer.writerow([e["folder"],e["state"],e["code"],e["module"],json.dumps(e["arguments"],ensure_ascii=False),
                             e["start"]," ".join(e["receipts"])])
    scripts={p.name:sha(p) for p in sorted(SRC.glob("*")) if p.is_file() and p.suffix in (".py",".md",".html",".json")}
    dump(out/"verified.json",dict(counts=Counter(e["state"] for e in entries),folders=len(entries),
          launch=sum(bool(e["module"]) for e in entries),list=sha(out/"jobs.jsonl"),csv=sha(out/"jobs.csv"),
          code=scripts,targets={k:sha(R/k) for k in targets}))
if __name__=="__main__":catalog(Path(sys.argv[1]),sys.argv[2:])
