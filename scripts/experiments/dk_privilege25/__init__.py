"""Matched teacher-only interventions on LongTutor."""
from pathlib import Path
from ..main24 import R as PRIOR, J, START, TEACHER, FIT, DEV, dump, rows, lines, sha, read, hidden, now, verify_plan
from ..grounded42 import inputs

R = J.parent / "dk_privilege25_20261221_r1"
SRC = Path(__file__).parent
PORT = 21592
GPU = "GPU-760c40d5-8d01-5096-8dba-8e3e117f1550"
CONTROL = PRIOR / "equal_fit02"
SOURCE = CONTROL / "payload"

def with_demo():
    original, fit, _ = inputs()
    for ref, x in zip(original, fit, strict=True):
        if ref["content"] != x["content"]:
            x["teacher"][-1]["content"] += (
                "\n同题教学示范（仅供备课）\n" + x["content"]
                + "\n可借鉴提问方式。历史事实只以学情记录为准，不推测学生用过的解法。"
            )
    return fit

def prepare():
    R.mkdir()
    plan = verify_plan()
    assert sha(CONTROL/"result/responses.jsonl")==read(CONTROL/"verified.json")["sha"]
    assert rows(SOURCE/"fit.jsonl")==rows(FIT) and sha(SOURCE/"dev.jsonl")==sha(DEV)
    lines(R/"demo.jsonl", with_demo())
    plan.update(arms={"equal":"reuse equal_fit02", "demo":"append 115 original DK examples to teacher",
                      "live":"append DK review of current rollout to teacher"},
                prior_plan=sha(PRIOR/"plan.json"), demo=sha(R/"demo.jsonl"),
                reference=sha(CONTROL/"verified.json"), port=PORT, uuid=GPU,
                identity="live SSH, strict host key, UUID lock", api_train=152, api_score=468,
                auto_grade=True, primary=["demo-equal","live-equal"], secondary=["vs 3.296","vs 3.191"],
                date=now(), source=sha(SOURCE/"bind.json"))
    dump(R/"plan.json",plan)
