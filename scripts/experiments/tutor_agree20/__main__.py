"""Explicit offline phases. No comparison files are read while the second review is pending."""

import argparse
import traceback
from pathlib import Path

from . import ROOT, log, stage


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("stage", default="sample01", nargs="?")
    b = sub.add_parser("deal")
    b.add_argument("stage")
    b.add_argument("groups", nargs="+")
    b.add_argument("--previous", default="-")
    v = sub.add_parser("read")
    v.add_argument("stage")
    v.add_argument("first", type=int)
    v.add_argument("last", type=int)
    r = sub.add_parser("lock")
    r.add_argument("stage")
    r.add_argument("deck")
    r.add_argument("annotations")
    c = sub.add_parser("compare")
    c.add_argument("stage")
    c.add_argument("last_lock")
    c.add_argument("first_labels", nargs="+", type=Path)
    a = p.parse_args()
    dest = stage(a.stage)
    if a.command == "read":
        from .review import display

        display(dest, a.first, a.last)
        return
    dest.mkdir(exist_ok=False, parents=True)
    log(dest, "start", command=a.command)
    try:
        if a.command == "sample":
            from .panel import make

            make(dest)
        elif a.command == "deal":
            from .review import deal

            deal(dest, a.groups, a.previous)
        elif a.command == "lock":
            from .review import lock

            if Path(a.annotations).name != a.annotations or not a.annotations.endswith(
                ".tsv"
            ):
                raise ValueError("Use a TSV file in this project's output folder")
            lock(dest, stage(a.deck), ROOT / a.annotations)
        else:
            from .agreement import compare

            compare(dest, a.last_lock, a.first_labels)
        log(dest, "done")
    except BaseException as e:
        # Do not echo answers, labels or ratings on failure.
        log(
            dest,
            "failure",
            error=type(e).__name__,
            trace=traceback.format_tb(e.__traceback__),
        )
        raise


if __name__ == "__main__":
    main()
