import time

from . import ARMS, R, hidden, inputs, launch, load, remote


def pipeline():
    hidden()
    while not (R / "draft01/verified.json").exists():
        time.sleep(5)
    if not (R / "review/jobs.json").exists():
        launch("teacher", ["review"])
    ctl = remote.connect()
    fit, dev = load()
    for arm in ARMS:
        if (R / (arm + "01/verified.json")).exists():
            continue
        if arm == "feedback":
            while (
                len(list((R / "review").glob("???.json")))
                + len(list((R / "review").glob("???.error")))
                < 128
            ):
                time.sleep(6)
        inp = inputs.build_arm(arm)
        for smoke in (True, False):
            tag = ("smoke_" if smoke else "") + arm + "01"
            print(time.ctime(), tag, flush=True)
            remote.spawn(ctl, tag, arm, smoke, inp, dev)
    print("done", ctl.queue())


if __name__ == "__main__":
    pipeline()
