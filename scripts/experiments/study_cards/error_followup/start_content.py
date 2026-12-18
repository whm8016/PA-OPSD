"""Foreground supervision, hidden Windows child. No model calls without a verified queue and accepted run."""
import sys,subprocess as sp,os,hashlib,json,re,datetime,shutil
from pathlib import Path
ROOT=Path("outputs/pa_opsd/error_followup_20261218_r1")
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text("utf8"))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def launch(source,attempt):
    assert os.name=="nt" and __debug__ and re.fullmatch("teach_full[0-9]+",source)
    assert re.fullmatch("run[0-9]+",attempt)
    out=ROOT/"content01"
    cfg=read(out/"config.json")
    assert cfg["cap"]==420 and cfg["source"]==source and cfg["auth"]==digest(ROOT/"本轮评分约定.md")
    assert cfg["code"]==digest(here/"official_content.py")
    assert read(ROOT/source/"verified.json")["pass"] and read(ROOT/source/"verified.json")["diag"]["n"]==140
    receipt=read(out/"approved.json")
    assert receipt==dict(config=digest(out/"config.json"),auth=cfg["auth"],jobs=digest(out/"jobs.jsonl"),cap=420,retries=0)
    if attempt!="run01":
        for f in out.glob("run*/pid.json"):
            alive=sp.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",
                "if (Get-Process -Id "+str(int(read(f)["pid"]))+" -ErrorAction SilentlyContinue) { exit 8 }"],
                creationflags=sp.CREATE_NO_WINDOW)
            assert alive.returncode==0
    d=out/attempt;d.mkdir()
    shutil.copyfile(__file__,d/"start_content.py")
    with (d/"run.log").open("xb") as log:
        p=sp.Popen([sys.executable,"-B","-u","-X","utf8",str(here/"official_content.py"),"send",source],
             creationflags=sp.CREATE_NO_WINDOW,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT)
        (d/"pid.json").write_text(json.dumps(dict(pid=p.pid,start=datetime.datetime.now().astimezone().isoformat())))
        print(p.pid,flush=True)
        rc=p.wait()
    (d/"exitcode").write_text(str(rc))
    print("exit",rc)
    return rc
if __name__=="__main__":sys.exit(launch(*sys.argv[1:]))
