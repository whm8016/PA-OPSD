import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

from scripts.experiments.evidence_evolution.prepare import build

if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "log.txt").open("w") as f, redirect_stdout(f):
        try:
            build(out, "ednet", 320000, 120000, source)
        except Exception:
            traceback.print_exc(file=f)
            raise
