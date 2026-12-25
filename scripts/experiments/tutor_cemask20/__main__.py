import argparse
import json
import re
import traceback
from datetime import datetime, timezone

from . import ROOT
from .package import prepare
from .verify import compare, verify


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(
        description="CPU-only mask setup and post-run checks"
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("prepare")
    build.add_argument("tag")
    build.add_argument("stage", choices=["fit"])
    build.add_argument("size", choices=["smoke", "full"])
    build.add_argument("--arm", choices=["mask", "placebo"], required=True)
    modes.add_parser("verify").add_argument("tag")
    pair = modes.add_parser("compare")
    pair.add_argument("tag")
    pair.add_argument("baseline")
    args = parser.parse_args()
    if not re.fullmatch("[a-z0-9_]+", args.tag):
        parser.error("Invalid job name")
    job = ROOT / args.tag
    if args.mode == "prepare":
        report = prepare(job, args.size == "smoke", args.arm)
    else:
        if not job.is_dir():
            parser.error("Unknown run")
        try:
            report = (
                verify(job) if args.mode == "verify" else compare(job, args.baseline)
            )
        except Exception:
            now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            (job / (args.mode + "_error_" + now + ".log")).write_text(
                traceback.format_exc(), encoding="utf8"
            )
            raise
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
