"""Build a self-contained payload by patching the pinned baseline at four audited sites."""

import difflib
import re
import shutil
import sys
import traceback
from datetime import datetime

from ..dk_teacher128 import BASE, dump, lines, read, rows, sha
from . import ANCHOR, PINS, ROOT, SRC
from .panel import derive

BASE_FILES = ("code.zip", "dev.jsonl", "fit.jsonl", "gpu.py", "learn.py")


def patched():
    base = (ANCHOR / "payload/original.py").read_text("utf8")
    pos = base.index("def losses(")
    end = base.index("def step(")
    text = (
        base[:pos]
        + (
            "from objective import keep_for, masked_losses, trace_direct\n\n\n"
            "def losses(ce_logits, targets, keep, arm):\n"
            "    return masked_losses(ce_logits, targets, keep, arm)\n\n\n"
        )
        + base[end:]
    )
    for old, new in [
        ("keep = [1] * len(gold)", "keep = keep_for(x, gold, encoded)"),
        ('if not k and arm == "route"', "if not k"),
        (
            "        cev = ce.item()",
            (
                "        trace = trace_direct(z, gold, keep, len(rows), ce)\n"
                '        append(out / "ce_trace.jsonl", dict(id=x["id"], **trace))\n'
                "        cev = ce.item()"
            ),
        ),
    ]:
        assert text.count(old) == 1
        text = text.replace(old, new)
    compile(text, "original.py", "exec")
    return text, "".join(
        difflib.unified_diff(
            base.splitlines(True),
            text.splitlines(True),
            fromfile="B0/original.py",
            tofile="payload/original.py",
        )
    )


def authorize(treatment):
    eligible = []
    for f in sorted(ROOT.glob("*/verified.json")):
        result = read(f)
        if result.get("treatment") != treatment or not result.get("smoke"):
            continue
        z = f.parent
        b = read(z / "payload/bind.json")
        if not all(sha(SRC / n) == v for n, v in b["sources"].items()):
            continue
        assert (
            result["passed"]
            and result["n"] == 4
            and result["fit"] == 4
            and result["steps"] == 1
        )
        assert (
            result["deterministic"] and result["teacher"] == BASE and result["api"] == 0
        )
        assert b["smoke"] and b["treatment"] == treatment and b["method"] == "forward3"
        assert (
            sha(z / "payload/bind.json")
            == read(z / "prepared.json")["bind"]
            == result["bind"]
        )
        assert all(sha(z / "payload" / n) == h for n, h in b["sha"].items())
        assert all(
            sha(z / n) == h for n, h in read(z / "returned.json")["files"].items()
        )
        assert result["sha"] == sha(z / "result/responses.jsonl")
        assert result["student"] == sha(z / "result/adapter/adapter_model.safetensors")
        eligible.append((z.name, sha(f)))
    if not eligible:
        raise ValueError("Need verified four-row smoke for same arm and code")
    return eligible[-1]


def check_package(job, plans, summary):
    p = job / "payload"
    b = read(p / "bind.json")
    assert b["kind"] == "fit" and b["arm"] == "joint" and b["method"] == "forward3"
    assert (
        b["parent"] == BASE
        and b["treatment"] == summary["treatment"]
        and type(b["smoke"]) is bool
    )
    assert set(b["sha"]) == {*BASE_FILES, "original.py", "objective.py", "mask.jsonl"}
    assert all(sha(p / n) == v for n, v in b["sha"].items())
    assert all(sha(p / n) == sha(ANCHOR / "payload" / n) for n in BASE_FILES)
    assert b["pins"] == {str(p): v for p, v in PINS.items()}
    assert b["sources"] == {x.name: sha(x) for x in sorted(SRC.glob("*.py"))}
    assert (p / "original.py").read_text("utf8") == patched()[0]
    assert sha(p / "objective.py") == sha(SRC / "objective.py")
    assert rows(p / "mask.jsonl") == plans and read(job / "panel.json") == summary
    if not b["smoke"]:
        pilot = ROOT / b["pilot"][0]
        assert sha(pilot / "verified.json") == b["pilot"][1]
        assert read(pilot / "payload/bind.json")["sha"] == b["sha"]
    return b


def prepare(job, smoke, treatment):
    assert __debug__ and re.fullmatch("[a-z0-9_]+", job.name)
    job.mkdir(parents=True)
    dump(
        job / "request.json",
        {
            "at": datetime.now().astimezone().isoformat(),
            "tag": job.name,
            "smoke": smoke,
            "treatment": treatment,
            "argv": sys.argv,
            "api": 0,
        },
    )
    try:
        pilot = None if smoke else authorize(treatment)
        plans, details, summary, _ = derive(treatment)
        p = job / "payload"
        p.mkdir()
        for name in BASE_FILES:
            shutil.copyfile(ANCHOR / "payload" / name, p / name)
        shutil.copyfile(SRC / "objective.py", p / "objective.py")
        code, diff = patched()
        (p / "original.py").write_text(code, encoding="utf8", newline="\n")
        (job / "original.diff").write_text(diff, encoding="utf8", newline="\n")
        dump(job / "panel.json", summary)
        lines(job / "evidence.jsonl", details)
        lines(p / "mask.jsonl", plans)
        for f in p.glob("*.py"):
            compile(f.read_text("utf8"), f.name, "exec")
        dump(
            p / "bind.json",
            {
                "kind": "fit",
                "method": "forward3",
                "parent": BASE,
                "arm": "joint",
                "smoke": smoke,
                "treatment": treatment,
                "pilot": pilot,
                "pins": {str(f): h for f, h in PINS.items()},
                "sources": {f.name: sha(f) for f in sorted(SRC.glob("*.py"))},
                "sha": {f.name: sha(f) for f in sorted(p.iterdir())},
            },
        )
        check_package(job, plans, summary)
        actual = details[:4] if smoke else details
        prepared = {
            "bind": sha(p / "bind.json"),
            "n": len(actual),
            "dev": 4 if smoke else 140,
            "steps": len(actual) // 4,
            "treatment": treatment,
            "smoke": smoke,
            "affected": sum(bool(x["masked"]) for x in actual),
            "ce": sum(x["n"] for x in actual),
            "keep": sum(x["k"] for x in actual),
            "api": 0,
            "executed": False,
        }
        dump(job / "prepared.json", prepared)
        return prepared
    except Exception:
        (job / "preparation_error.log").write_text(
            traceback.format_exc(), encoding="utf8"
        )
        raise
