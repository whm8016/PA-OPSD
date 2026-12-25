"""One slot per authorized request, serial transport per process. No Content scoring."""

import os, sys, subprocess, ctypes, datetime
from . import OUT, rows, read, sha, dump
from ..adaptive.review import Reviewer, verify_provider, deck

PLAN = "00373ee135f908239e64e5de96d5c921e9cd1f85b7fad11c3be4d674945fc861"
LABELS = [
    "错判正误",
    "编造过程",
    "牵强类比",
    "表扬缺据",
    "忽略前提",
    "关系建模",
    "计算推导",
    "泄露答案",
    "引导错位",
    "步骤负担",
    "表达混乱",
    "策略偏离",
]
TASK = (
    """你审阅真实数学导师的回复。逐条独立求解核对，不根据词频或同组其他回复推测对错。只知道卡上列出的题和结果，答对不证明具体解法。把明说正误与情感表扬分开。缺图或证据不足时留空。不要要求所有题引用历史，不把知识点标签差异当错误。记录明确失误及值得保留的具体做法，每条至多三个坏例和两个好例。好例用它成功规避的错误分类，不能把没有犯错当作好例。分类仅限"""
    + "、".join(LABELS)
    + """。对每个rid均返回一项。每项events可为空。quote是原回复中连续逐字短引文，不少于四字；reason简短说明原因和正确依据。严格结构 {"items":[{"rid":整数,"events":[{"label":"分类","kind":"bad或good","quote":"原文","reason":"理由"}]}]}。"""
)


def load_data(folder):
    if not __debug__ or sha(folder / "plan.json") != PLAN:
        raise ValueError("unapproved plan")
    p = read(folder / "plan.json")
    assert p["cases"] == sha(folder / "cases.jsonl") and p["summary"]["cap"] == 110
    return p, rows(folder / "cases.jsonl")


class Local(Reviewer):
    cap = 1

    def __init__(self, path):
        assert os.name == "nt" and not ctypes.windll.kernel32.GetConsoleWindow()
        self.path = path
        self.client = None
        self.provider = verify_provider()


def material(cases, batch):
    return [{k: cases[i][k] for k in ("rid", "context", "reply")} for i in batch]


def worker(folder, phase, shard, auth):
    p, cs = load_data(folder)
    if (folder / "followup.json").exists():
        raise PermissionError("Completed authorization")
    if auth != "bupt-110-" + PLAN or deck.MODEL != p["model"]:
        raise ValueError("authorization")
    if phase == "annotate":
        jobs = [(TASK, material(cs, b)) for b in p["batches"]]
        assert len(jobs) == 86
    else:
        assert phase in ("propose", "check")
        jobs = read(folder / (phase + ".json"))
        assert len(jobs) <= (9 if phase == "propose" else 7)
    client = None
    order = (
        range(shard, len(jobs), 4) if shard >= 0 else range(len(jobs) + shard, -1, -6)
    )
    for j in order:
        slot = folder / f"{phase}_{j:03d}"
        if (slot / "answer.json").exists():
            continue
        try:
            slot.mkdir()
        except FileExistsError:
            continue
        if list(slot.glob("*.claim")):
            continue
        if client is None:
            client = Local(slot)
        client.path = slot
        try:
            v = client.ask(*jobs[j])
            dump(slot / "answer.json", v)
            print(j, "received", flush=True)
        except Exception as exc:
            print(j, type(exc).__name__, flush=True)
            if not isinstance(exc, ValueError):
                raise RuntimeError("Review transport or incomplete body") from None


def launch(name, phase, auth):
    root = OUT / name
    load_data(root)
    stamp = datetime.datetime.now().strftime("%H%M%S_%f")
    shards = range(-1, -7, -1) if phase == "backfill" else range(4)
    if phase == "backfill":
        phase = "annotate"
    for i in shards:
        log = root / f"{stamp}_{phase}_{i}.log"
        with log.open("xb") as w:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    "-X",
                    "utf8",
                    "-m",
                    __package__ + ".collect",
                    "work",
                    name,
                    phase,
                    str(i),
                    auth,
                ],
                stdout=w,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            print(proc.pid, log)


if __name__ == "__main__":
    if sys.argv[1] == "launch":
        launch(*sys.argv[2:])
    else:
        worker(OUT / sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
