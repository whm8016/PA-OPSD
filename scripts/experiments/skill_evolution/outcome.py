"""Compare swapping the two conflicting scores with swapping just their timestamps."""

import sys
from pathlib import Path

import run as r
from cases import rows
from challenge import fit
from learn import read

import external


def main():
    mode = sys.argv[1]
    r.init()
    prog = read("../probe02/skill.json")["program"]
    if mode == "check":
        fit(r.start, "outcome", 42, 1, prog, True)
        r.evaluate(rows("source1")[:6], "short")
    elif mode == "train":
        for seed in (42, 314, 2718):
            parent = r.start
            for i in range(1, 4):
                parent = fit(parent, "outcome", seed, i, prog)
                print("saved", seed, i, r.sha(parent), flush=True)
    else:
        f = Path("fresh01.json")
        assert (
            r.sha(f)
            == "435e8672dd01c29b4850fbec2bf5c14099779d7bc8a56d1bf976b663ea9aa91e"
        )
        xs = read(f)
        for seed in (42, 314, 2718):
            for arm in ["outcome", "random", "fixed", "adaptive"]:
                p = "outcome01" if arm == "outcome" else f"practice{seed}"
                r.restore(Path(f"../{p}/{arm}{seed}_r3/adapter_model.safetensors"))
                external.evaluate(xs, arm + str(seed))


if __name__ == "__main__":
    main()
