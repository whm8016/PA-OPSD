"""CPU-only CLI. Pilot can run before any new responses exist."""

import argparse
import re

from . import ROOT


def path(name, prefix):
    assert re.fullmatch(prefix + r"[a-z0-9_]+", name)
    return ROOT / name


def main():
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("pilot").add_argument("out")
    for action in ("deal", "show", "lock", "replay", "score"):
        cmd = sub.add_parser(action)
        cmd.add_argument("deck")
        if action == "deal":
            cmd.add_argument("tag")
        elif action == "show":
            cmd.add_argument("batch", type=int)
        else:
            cmd.add_argument("marks")
            if action == "score":
                cmd.add_argument("out")
    args = p.parse_args()
    if args.action == "pilot":
        from .pilot import run

        run(path(args.out, "pilot"))
        return
    deck = path(args.deck, "deck")
    if args.action == "deal":
        from .deck import prepare

        assert re.fullmatch("admit[a-z0-9_]+", args.tag)
        prepare(args.tag, deck)
    elif args.action == "show":
        from .deck import inspect

        inspect(deck, args.batch)
    else:
        from .review import lock, replay

        marks = path(args.marks, "marks")
        if args.action == "lock":
            lock(deck, marks)
        elif args.action == "replay":
            print(len(replay(deck, marks)))
        else:
            from .compare import score

            score(deck, marks, path(args.out, "score"))


if __name__ == "__main__":
    main()
