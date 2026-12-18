"""Same optimizer, model and order as locate, excluding two disputed train drafts."""

import sys, inspect
from pathlib import Path
from . import locate
from .prepare import H, digest, load, dump, write, rows
from ..tutor_handoff.model import read_tags


def screened(pack, name):
    assert name == "train"
    return [r for j, r in enumerate(read_tags(pack, name)) if j not in (8, 63)]


def main(out):
    assert all(
        digest(Path(f)) == h for f, h in load(out.parent / "fit01/lock.json").items()
    )
    old = locate.read_tags
    try:
        locate.read_tags = screened
        locate.run(out, False)
    finally:
        locate.read_tags = old
    dump(
        out / "change.json",
        {str(f): digest(f) for f in [Path(__file__), out.parent / "校正.md"]},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
