"""Review the earlier screen and save a draft experience. Never feed it to any model."""
import csv
import re
from collections import Counter

from . import BASE
from .common import TRAIN, checked, data, dump, lines, sha, stem
from .experience import LINEAGE, signal
from .panel import FIRST, advice
from .state import event
from ...tutor_repair.task import H, date, facts, q, split

# These are manually designed examples, not model generations or a new scored arm.
QUESTIONS = {
    "goal": ("770", "上次问女生有多少人，这次问全班。求出女生人数以后，还要加上哪一部分？"),
    "inverse": ("770", "上次也有“比女生的两倍少”。这次男生有 27 人，比女生的两倍少 3 人。从 27 还原到女生的两倍，该加 3 还是减 3？"),
    "roles": ("770", "上次和这次都在比较男生和女生人数。请读一遍“男生人数比女生人数的两倍少 3 人”，这里取两倍的是谁的人数？"),
    "compare": ("3816", "那次是被减数末尾多写了零。这次减数漏了零，被减数不变，差会变大还是变小？"),
    "effect": ("3814", "那次把减数 38 看成了 26。这次也是减数变小，被减数不变。算出的差会比正确的差大还是小？"),
    "example": ("3816", "那次在被减数末尾添了零，这次在减数末尾漏了零。先看 95 − 80，减数漏掉末尾的零会写成多少？"),
    "identify": ("3816", "那次变的是减号前的数。先看 95 − 80，这次说的“减数漏零”会改变算式里的哪一个数？"),
    "missing": ("3815", "那次写错的是被减数。这次漏零的是减数。请在 95 − 80 里指出哪个数是减数。"),
}
CHECKS = {"770": ("31", "2倍少5人", "女生有人"), "3816": ("被减数末尾多写",),
          "3814": ("减数38看成了26",), "3815": ("被减数十位",)}


def illustration(row):
    prior = [event(raw, p) for raw, p in zip(row["visible"], row["positions"], strict=True)]
    now = event(row["source"], 200, hidden=True)
    assert all(v.date < now.date and v.q != now.q and v.pos < now.pos for v in prior)
    assert {v.q: v.ok for v in prior} == row["results"]
    option = advice(now.q, prior)
    assert option == row["advice"]
    if option == "identify" and "3816" not in row["results"]:
        option = "missing"
    ref, ask = QUESTIONS[option]
    v = next(s for s in prior if s.q == ref)
    assert all(needle in v.body for needle in CHECKS[ref])
    assert now.q == row["q"] == ("3261" if ref == "770" else "3817")
    description = "答对了" if v.ok else "做过"
    body = f"你{description}[{ref}]。" + ask
    assert not signal(body, row["results"])["claim"]
    assert not re.search("120|134|十倍|10倍|全班有42|女生有15", body)
    return dict(i=row["i"], q=now.q, recommendation=option, ref=ref, prior_ok=v.ok,
                evidence_position=v.pos, evidence=v.body, demonstration=body, scored=False)


def run(out, experience, panel, reading):
    raw = data.read_jsonl(checked(experience, "paired.jsonl"))
    settings = data.read_json(checked(experience, "settings.json"))
    label_file = BASE/"旧稿逐句复核.tsv"
    with label_file.open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    judgments = {(int(y["旧档行号"]), y["轨迹"], y["原句"]): y for y in labels}
    assert len(judgments) == len(labels)
    origin = LINEAGE/"panel01/train.jsonl"
    assert data.digest(origin) == settings["public"]
    traits = {r["id"]: r for r in data.read_jsonl(origin)}
    originals = {r["sample_id"]: i for i, r in enumerate(data.read_jsonl(TRAIN), 1)}
    proposals = []
    by_route = {}
    for name, h in settings["inputs"].items():
        source = LINEAGE/("capture01" if name == "parent" else "fit01")/"result"/(name+"_train.jsonl")
        assert data.digest(source) == h
        drafts = {r["id"]: r for r in data.read_jsonl(source)}
        for row in raw:
            sid = row["id"]
            text = drafts[sid]["content"]
            check = row["signals"][name]
            assert sha(text) == check["body_sha"]
            assert signal(text, row["visible"])["quotes"] == check["quotes"]
            if not check["claim"]:
                continue
            t = traits[sid]
            assert t["i"] == row["i"] and t["prompt"] == drafts[sid]["prompt"]
            current, card, _ = split(t)
            assert set(card) == {H, "相关作答数", "正确数", "距最近相关作答天数", "同题型相关历史"}
            assert all(isinstance(v, (int,float)) for v in card["同题型相关历史"])
            curr, right, wrong = facts(t)
            assert row["q"] == curr
            for quote in check["quotes"]:
                annotation = judgments.pop((row["i"], name, quote))
                key = annotation["引题"]
                assert key == re.findall(r"\[(\d+)\]", text.split(quote)[0])[-1]
                assert key in right | wrong and row["visible"][key] == int(key in right)
                previous = [s for s in card[H] if q(s) == key]
                assert previous and all(date(s) < date(current) for s in previous)
                assert len({stem(s) for s in previous}) == 1
                support = annotation["结论"] == "可核实"
                if support:
                    assert "单选:" in previous[0] and quote == "当时你选对了选项。" and key in right
                proposals.append(dict(lineage_index=row["i"], train_index=originals[sid], q=curr,
                    route=name, draft=text, quote=quote, ref=key, previous=previous, old_ok=key in right,
                    evidence=annotation["结论"], note=annotation["依据"], supported=support))
        reviewed = [r for r in proposals if r["route"] == name]
        by_route[name] = dict(screened=len(raw), hits=len(reviewed),
                              unsupported=sum(not r["supported"] for r in reviewed))
    assert not judgments
    lines(out/"review.jsonl", proposals)
    cases = data.read_jsonl(checked(panel, "samples.jsonl"))
    assert {r["i"] for r in cases}.isdisjoint(r["train_index"] for r in proposals)
    illustrations = [illustration(r) for r in cases]
    lines(out/"demonstrations.jsonl", illustrations)
    old = [r for r in proposals if r["lineage_index"] == 194]
    assert len(old) == 2 and all(r["ref"] == "2282" and not r["old_ok"] for r in old)
    assert {re.search("选了([A-D])", r["quote"])[1] for r in old} == {"B","D"}
    rule = dict(status="candidate_only", revision=1, use_in_training=False,
        scope="历史只呈现题面、作答时间和正误，没有可核验的学生解法或选择。",
        instruction="说出旧题要求和已知的作答结果。遇到未经记录的解法、选项或具体错因，改问一个当下能做的数学问题。不要预设学生当时做了哪一步。",
        counterexamples=["当时你选对了选项。（单选且结果正确）","那道题给出两条对角线互相垂直。（题面有该条件）"],
        do_not_transfer="若学生实际解答、选项或口述已可见，须逐句核对证据。不能机械删掉所有第二人称叙述。",
        examples=[r for r in illustrations if r["i"] in FIRST],
        test="在未参与归纳的新学生和新题上比较同一教师有无此经验的配对原稿。隐去组别，保留错案、空稿及安全反例。")
    dump(out/"candidate.json", rule)
    # Estimate the blind spots of the screen on the 23-student development material only.
    # The screen was designed with these cases in mind. This is not held-out accuracy.
    dev = data.read_jsonl(checked(reading, "paired.jsonl"))
    matrix = Counter((int(not r["fact_ok"]), int(signal(r["draft"], r["results"])["claim"])) for r in dev)
    summary = dict(reviewer="Codex", retrospective=True, source=data.digest(label_file),
        reference_judgments=data.digest(checked(reading, "paired.jsonl")), by_route=by_route,
        n=len(proposals), people=len({x["lineage_index"] for x in proposals}),
        unsupported_people=len({x["lineage_index"] for x in proposals if not x["supported"]}),
        unsupported_questions=len({x["q"] for x in proposals if not x["supported"]}),
        counts=Counter(r["evidence"] for r in proposals), comparison_194=old[0]["train_index"],
        confusion_23_dev_fact_failure_by_hit=[[matrix[(i,j)] for j in [0,1]] for i in [0,1]],
        demonstration_count=len(illustrations), generated=0, trained=0, api=0)
    dump(out/"results.json", summary)
    print(summary)
