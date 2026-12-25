"""A single GPU queue for the original readout and its tokenization cross-check."""
import ctypes
import subprocess
import sys
import time
from pathlib import Path
from .dispatch import HERE, dump, read, sha


def run(out, wait, port, name):
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    assert Path(sys.executable).name.lower() == "pythonw.exe"
    root = out.parent
    prior = root / wait
    job = root / name
    assert wait == "devRead01" and name.startswith("family") and not job.exists()
    pre = read(prior / "launch.json")
    assert pre["module"].endswith(".dev_readout_dispatch")
    assert pre["args"] == [port] and not pre["console"]
    assert read(prior / "plan.json")["updates"] == 0
    launcher = HERE.parent / "harness_forward140/silent.py"
    module = "scripts.experiments.v4_opsd128.family_dispatch"
    entries = [HERE / n for n in ("family_dispatch.py", "family_forward.py")]
    cmd = [sys.executable, "-B", "-X", "utf8", str(launcher), str(job), module, port]
    cfg = dict(wait=wait, port=port, jobs=[name], console=False, cmd=cmd,
               entry=sha(Path(__file__)), launcher=sha(launcher), flags=subprocess.CREATE_NO_WINDOW,
               sources={p.name: sha(p) for p in entries}, updates=0, api=0)
    dump(out / "plan.json", cfg)
    print(time.time(), "waiting for transfer", wait, flush=True)
    while not (prior / "exit.txt").exists():
        time.sleep(2)
    assert (prior / "exit.txt").read_text().strip() == "0"
    receipt = read(prior / "received.json")
    assert receipt["updates"] == receipt["api"] == 0 and receipt["scored"] == 3132
    assert all(sha(p) == cfg["sources"][p.name] for p in entries)
    assert sha(launcher) == cfg["launcher"]
    job.mkdir()
    print(time.time(), "start", name, flush=True)
    with (out / (name + ".log")).open("xb") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    assert (job / "exit.txt").read_text().strip() == "0"
    assert not read(job / "launch.json")["console"]
    gpu = root / (name + "_gpu")
    assert read(gpu / "transfer.json")["sha"] == sha(gpu / "return.tgz")
    assert read(gpu / "result/done.json")["updates"] == 0
    print(time.time(), name, "transferred", flush=True)
    dump(out / "verified.json", cfg)


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
