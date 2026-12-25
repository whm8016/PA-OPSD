"""Continue only after the hidden training transport has returned and passed checks."""

import ctypes, os, subprocess, sys, time, shutil, traceback
from .run import ROOT, b


def main(out, train, accept, generation, scored, paired):
    assert os.name == "nt" and not ctypes.windll.kernel32.GetConsoleWindow()
    assert os.environ["PYTHONHASHSEED"] == "0"
    until = time.monotonic() + 28800
    status = ROOT / train / "status"
    while not status.exists() and time.monotonic() < until:
        time.sleep(12)
    assert status.read_text() == "complete"
    commands = []
    if train == "prior_short01":
        commands = [
            ("control", ["prior_accept01", "audit", train]),
            ("control", ["prior_smoke01", "serve", train, "prior_accept01"]),
            ("control", ["prior_smoke_read01", "read", "prior_smoke01"]),
            ("prior", ["prior01", "full"]),
        ]
        train = "prior01"
    if train == "short04":
        commands = [
            ("control", ["accept04", "audit", train]),
            ("run", ["plain02", "plain"]),
        ]
        train = "plain02"
    groups = ["generate02", generation] if train.startswith("prior") else [generation]
    commands.extend(
        [
            ("control", [accept, "audit", train]),
            ("control", [generation, "serve", train, accept]),
            ("control", [scored, "read", generation]),
            ("paired", [paired, *groups]),
        ]
    )
    for entry, args in commands:
        command = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-m",
            __package__ + "." + entry,
            *args,
        ]
        print(command, flush=True)
        with (ROOT / (args[0] + ".log")).open("xb") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=True,
            )
        assert (ROOT / args[0] / "status").read_text() == "complete"
    b.save(out / "done.json", dict(generation=generation, paired=paired))


if __name__ == "__main__":
    tag, *args = sys.argv[1:]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    b.save(out / "plan.json", args)
    try:
        main(out, *args)
        (out / "status").write_text("complete")
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        (out / "status").write_text("failed")
        raise
