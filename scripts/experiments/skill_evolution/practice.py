"""Matched hard supervision under fixed, uniformly random, or student-selected interventions."""

import sys

import run as r
from challenge import fit
from learn import read


def main():
    r.init()
    prog = read("../probe02/skill.json")["program"]
    assert read("../probe02/admission.json")["passed"]
    seed = int(sys.argv[1])
    for mode in ("adaptive", "fixed", "random"):
        parent = r.start
        for i in range(1, 4):
            parent = fit(parent, mode, seed, i, prog)
            print("saved", mode, i, r.sha(parent), flush=True)


if __name__ == "__main__":
    main()
