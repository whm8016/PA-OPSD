"""Locked comparisons, none of the inputs contain teacher notes or reference diagnoses."""

import sys
from pathlib import Path

import run as r
from cases import rows
from learn import read

import external


def main():
    names = sys.argv[1:]
    r.init()
    xs = rows("final")
    kc = external.load()
    paths = {"base": r.start}
    skills = {}
    for i in range(1, 4):
        d = Path("../round0" + str(i))
        if not (d / "state.json").exists():
            break
        st = read(d / "state.json")
        if "method" in st["skill"]:
            skills[i] = st["skill"]
        if (d / "candidates.json").exists():
            for arm, v in read(d / "candidates.json").items():
                paths[arm + str(i)] = Path(v["path"])
        paths["parent" + str(i)] = Path(st["parent"])
    for tag in names:
        if tag.startswith("p_"):
            _, seed, mode, i = tag.split("_")
            paths[tag] = Path(
                f"../practice{seed}/{mode}{seed}_r{i}/adapter_model.safetensors"
            )
    manifest = {}
    for tag in names:
        if tag.startswith("retrieve"):
            n = int(tag[-1])
            path = r.start if n == 1 else paths["parent" + str(n - 1)]
            spec = skills[n]
            r.restore(path)
            r.evaluate(xs, tag, spec["method"], spec)
        else:
            path = paths[tag]
            r.restore(path)
            r.evaluate(xs, tag)
            external.evaluate(kc, tag)
        manifest[tag] = {"path": str(path), "sha": r.sha(path)}
        r.save("checkpoints", manifest)


if __name__ == "__main__":
    main()
