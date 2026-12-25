"""Run the remaining stages sequentially, with a new ledger directory for each."""
from pathlib import Path
import sys
import time
import subprocess

from .batch import ROOT, read, save, start, sha, CAP, load_rows

STAGES = ("original", "rewrite", "verify", "blind")


def advance(work):
    while not (work / "exit.json").exists():
        if (ROOT / "pause").exists():
            return
        time.sleep(5)
    if read(work / "exit.json")["missing"]:
        print("unfinished", work)
        return
    stage = work.name.split("_")[0]
    index = STAGES.index(stage) + 1
    if index == len(STAGES):
        print("blind review complete")
        return
    rows = load_rows()
    remaining = len(rows) * (len(STAGES) - index)
    if remaining + len(list(ROOT.glob("calls/*/*.claim"))) > CAP:
        raise RuntimeError("insufficient request budget")
    if stage == "rewrite":
        save(ROOT / "frozen.json", {
            str(row["i"]): sha(ROOT / stage / f"{row['i']:03d}.json") for row in rows})
    if stage in ("verify", "rewrite"):
        pins = read(ROOT / "frozen.json")
        for row in rows:
            if sha(ROOT / "rewrite" / f"{row['i']:03d}.json") != pins[str(row["i"])]:
                raise ValueError("candidate changed")
    if (ROOT / STAGES[index]).exists():
        raise RuntimeError("next stage already exists")
    start(STAGES[index])
    work = max((ROOT / "calls").glob(STAGES[index] + "_*"))
    advance(work)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        advance(Path(sys.argv[1]))
    else:
        work = max((ROOT / "calls").glob("original_*"))
        monitor = ROOT / ("monitor_" + str(time.time_ns()))
        monitor.mkdir()
        with (monitor / "run.log").open("xb") as log:
            p = subprocess.Popen([sys.executable, "-u", "-B", "-X", "utf8", "-m",
                __package__ + ".sequence", str(work)], stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        save(monitor / "start.json", dict(pid=p.pid, stage=str(work), at=time.time()))
        print(monitor, p.pid)
