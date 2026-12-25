"""Teacher notes and position ablations on the archived joint-42 continuation."""
from datetime import datetime
from pathlib import Path

from ..dk_joint42 import (
    CFG, PANEL, START, TEACHER, R as J, dump, hidden, lines, read, rows, sha,
)
from ..grounded42 import R as G

HERE = Path(__file__).resolve().parent
R = J.parent / "main24_20261221_r1"
OLD = J / "b02"
PORT = 21592
UUID = "GPU-79418353-64b7-50fa-90c9-0d36c9aafdda"
IDENTITY = G / "identity06_21592.json"
REPORT = Path("docs/开题报告最终版.docx")
FIT = OLD / "payload/fit.jsonl"
DEV = OLD / "payload/dev.jsonl"
PINS = {
    REPORT: "9beb232adcf29c0a577b2f249baca3da53ad22cb6248d23d387446c5f9a37618",
    IDENTITY: "246461d2d82218f907ec98d690fc0d180578d3409c8c5c5b226fc42c7383f50c",
    OLD / "payload/bind.json": "79e3dcaa954692d24b692a400cc6b73e38a3063e282b710f7889b738356aa4d4",
    OLD / "verified.json": "b4c5b0782ba2aab8424166af16312e7dd1454a2dd4417c0926c08f4dd53d68dd",
}


def now():
    return datetime.now().astimezone().isoformat()


def manifest():
    from ..grounded42 import inputs
    for path, digest in PINS.items():
        assert sha(path) == digest, path
    src = read(OLD / "payload/bind.json")
    assert src["teacher"] == TEACHER and src["start"] == START and src["config"] == CFG
    assert all(sha(OLD / "payload" / f) == h for f, h in src["sha"].items())
    a, b, dev = inputs()
    assert rows(FIT) == b and rows(DEV) == dev
    assert len({r["id"].split("|")[0] for r in b + dev}) == 268
    assert read(IDENTITY)["port"] == PORT and read(IDENTITY)["uuid"] == UUID
    return dict(
        proposal=str(REPORT), proposal_sha=sha(REPORT), design=sha(R/"预案.md"),
        upstream="ba40af3b9e976f5960c42a15a645c0e9c3a7d718",
        fit=[r["id"] for r in b], dev=[r["id"] for r in dev], fixed=sha(PANEL),
        fit_questions=57, dev_questions=92, pool=420, sealed=False,
        old_bind=sha(OLD/"payload/bind.json"), history=sha(OLD/"verified.json"),
        fit_file=sha(FIT), dev_file=sha(DEV), teacher=TEACHER, student=START,
        config=CFG, seed=42, batch=4, steps=32, lr=5e-5, weight_decay=0,
        cap=192, temperature=0.8, top_p=0.95, dropout=0,
        arms={"equal":"M2u", "feedback":"M3", "local":"M4", "experience":"M5"},
        ce=0.5, forward_kl=0.5, opening_multiplier=1, first_8_historical=3,
        port=PORT, uuid=UUID, identity=sha(IDENTITY), api_train=0, auto_grade=False,
    )


def verify_plan():
    plan = manifest()
    assert read(R / "plan.json") == plan
    return plan


if __name__ == "__main__":
    dump(R / "plan.json", manifest())
