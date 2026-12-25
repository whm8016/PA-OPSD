"""Acquire the shared laptop mutex for one frozen forward job and keep the wait separate."""
import re
import sys
from pathlib import Path

from . import desk, R, dump, sha, hidden, read
from ..main24 import desk as shared


def check(mode, action, name, extra):
    assert action == "run" and mode in ("desk", "grow")
    if mode == "grow":
        assert re.fullmatch(r"grow_(smoke|fit)[5-9]\d", name)
        assert len(extra)==1 and re.fullmatch(r"growplan\d+",extra[0])
    else:
        route, _, _ = desk.label(name)
        if route == "revisit":
            assert len(extra)==1 and re.fullmatch(r"relation_fit[5-9]\d",extra[0])
        else:
            assert route in ("probe","relation") and not extra


def run(tag, mode, action, name, *extra):
    assert __debug__ and re.fullmatch(r"slot\d+",tag)
    hidden()
    check(mode,action,name,extra)
    job=R/name
    track=R/tag
    track.mkdir()
    dump(track/"queued.json",dict(at=desk.stamp(),entry=sha(Path(__file__)),args=[mode,action,name,*extra],
        lock=shared.LOCK,helper=sha(Path(shared.__file__)),controller=sha(Path(desk.__file__)),
        update=False,api=0,device=shared.DEVICE,minimum=shared.MINFREE))
    try:
        assert not job.exists()
        with shared.available(track/"wait.log") as card:
            assert not job.exists()
            dump(track/"acquired.json",dict(at=desk.stamp(),card=card,job=name))
            if mode=="desk":
                desk.together(job,extra[0] if extra else None)
                desk.run_child(job)
                desk.verify(job)
            else:
                from . import grow
                grow.run(name,extra[0],False)
        info=read(job/"verified.json")
        assert info["steps"]==info["api"]==0
        assert sha(job/"verified.json")==read(job/"review.json")["summary"]
        dump(track/"done.json",dict(at=desk.stamp(),job=name,review=sha(job/"review.json"),
            forward=info["forward"],steps=0,api=0))
    except BaseException as err:
        dump(track/"failed.json",dict(at=desk.stamp(),job=name,created=job.exists(),
            launched=(job/"local_launch.json").exists(),error=type(err).__name__))
        raise


if __name__=="__main__":
    run(*sys.argv[1:])
