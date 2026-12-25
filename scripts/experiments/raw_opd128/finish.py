"""Recover only missing scores. Keep the original common API ledger and lock."""
from .handoff import finished, LAUNCH, Path, sys, subprocess, os, ctypes, time, dump, read, sha


def main(out):
    root=out.parent
    assert not ctypes.windll.kernel32.GetConsoleWindow() and os.environ["PYTHONHASHSEED"]=='0'
    def run(stage,module,*args,block=True):
        job=root/stage
        job.mkdir()
        argv=[sys.executable,"-B","-X","utf8",str(LAUNCH),str(job),"scripts.experiments.raw_opd128."+module,*args]
        with (out/(stage+".log")).open("xb") as f:
            proc=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        dump(out/(stage+".json"),dict(argv=argv,pid=proc.pid,time=time.time()))
        print(stage,proc.pid,flush=True)
        if block:
            assert proc.wait()==0 and finished(job)
        return proc
    dump(out/"config.json",dict(source=sha(Path(__file__)),ledger="content01",jobs=["A_full03","R_full03"],cap=735))
    for a in "AR":
        assert finished(root/(a+"_full03"))
    while not finished(root/"grade01_H"):
        time.sleep(10)
    assert not (root/"grade01_B").exists()
    score=run("grade02","score","queue","A_full03","R_full03",block=False)
    while not finished(root/"laneB02"):
        time.sleep(10)
    run("idle21592","idle","21592","lane21592","laneB02",block=False)
    assert score.wait()==0 and finished(root/"grade02")
    while not finished(root/"grade01"):
        time.sleep(10)
    run("report01","analyze","SABERH","A=grade02","R=grade02")
    dump(out/"verified.json",dict(report=sha(root/"report01/verified.json")))


if __name__=="__main__":
    main(Path(sys.argv[1]))
