"""Watch verified results and notify promptly when the GPU is done, independently of grading."""

import subprocess
import sys
import time

from . import R, evidence, hidden, launch


def main():
    hidden()
    while not (R / "feedback01/verified.json").exists():
        time.sleep(15)
    print("GPU results received", flush=True)
    launch("idle", [])
    evidence.run(True)
    while not any(
        "done (" in p.read_text("utf8", errors="replace")[-160:]
        for p in R.glob("*_grade.log")
    ):
        time.sleep(15)
    for module in ["compare", "view"]:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "-m",
                __package__ + "." + module,
                "final01",
            ],
            check=True,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    print("postprocessing complete")


if __name__ == "__main__":
    main()
