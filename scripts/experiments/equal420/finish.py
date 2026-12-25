"""Monitor local receipts and publish checked results after both originals are writable."""
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

from ..dk_teacher128 import hidden
from .deliver import PPT, candidates, current_route, publish
from .prepare import RUN, read, sha, write


def exists_lock(path):
    return any(p.name.endswith(path.name[2:]) for p in path.parent.glob("~$*"))


def run(formal):
    hidden()
    end = time.monotonic()+8*60*60
    popup = None
    score = RUN/"scores_final/summary.json"
    holding = False
    while time.monotonic()<end:
        if popup is None and (RUN/formal/"verified.json").is_file() and not (RUN/"idle01.log").exists():
            with (RUN/"idle01.log").open("xb") as log:
                popup=subprocess.Popen([sys.executable,"-B","-u","-X","utf8","-m",__package__+".idle",formal],
                                       stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW,env=os.environ.copy())
        if score.exists():
            try:
                data=read(score)
            except ValueError:
                time.sleep(5)
                continue
            if not exists_lock(PPT) and not exists_lock(current_route()):
                break
            if not holding:
                holding=True
                write(RUN/"delivery_waiting.json",dict(score=sha(score),ppt_open=exists_lock(PPT),
                      route_open=exists_lock(current_route()),valid=data["valid"],n=data["n"]))
                print("Results ready; waiting for original files to close",flush=True)
        time.sleep(30)
    else:
        raise TimeoutError("Experiment or document lock still pending")
    stamp=time.strftime("%Y%m%d_%H%M%S")
    folder=RUN/("delivery_"+stamp)
    candidates(folder)
    tools=Path(".codex_tmp/equal420_layout_check")
    for script,args in (
        (tools/"render.ps1",["-InputDeck",str(folder/"ready.pptx"),"-RenderSubDir","slides_"+stamp]),
        (tools/"word_render.ps1",["-InputDoc",str(folder/"ready.docx"),"-Title","1.13 续　第二轮 420 人的位置等权对照"]),
    ):
        result=subprocess.run(["powershell.exe","-NoProfile","-File",str(script),*args],
                              stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              timeout=300,creationflags=subprocess.CREATE_NO_WINDOW)
        (folder/(script.stem+".log")).write_bytes(result.stdout)
        if result.returncode:
            raise RuntimeError((script,result.returncode))
    import pymupdf
    with pymupdf.open(folder/"route-review.pdf") as route:
        assert len(route)==1
        words=route[0].get_text()
        assert all(key in words for key in ("第二轮 420 人","2.979","3.191","scores_final/paired.jsonl"))
    rendered=tools/("slides_"+stamp)
    verified=read(rendered/"check.json")
    (folder/"visual").mkdir()
    for page in ("06.png","18.png"):
        shutil.copyfile(rendered/page,folder/"visual"/page)
    write(folder/"visual/check.json",verified)
    publish(folder)
    print(folder,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
