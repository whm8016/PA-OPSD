"""Validate the published markdown tables against already frozen audit stages."""

import datetime as dt
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

from ..dk_teacher128 import MATCH, PANEL, dump, read, rows, sha
from .__main__ import JOBS, OUT, SRC

REPORT = OUT / "实际CE正文核查.md"
STAGES = "seal01 deck01 witness01 labels01 audit01 verify01".split()
GROUPS = "all replaced fallback".split()
SIDES = ("old", "new")
ORDER = [(g, k) for g in GROUPS for k in SIDES]


def numbers(row):
    return [int(value.replace(",", "")) for value in row]


def tables(md):
    data = []
    for chunk in md.split("\n\n"):
        if chunk.startswith("| "):
            a = [
                [w.strip() for w in line.strip("|").split("|")]
                for line in chunk.splitlines()
                if line.startswith("| ")
            ]
            assert all(len(row) == len(a[0]) for row in a)
            data.append(a[2:])
    assert [len(a) for a in data] == [4, 3, 6, 5, 3, 5]
    return data


def archive_facts():
    # Only the ID and question ID from the 420-person metadata list are needed.
    meta = MATCH.parent / "audit.jsonl"
    prior = {x["id"]: str(x["qid"]) for x in rows(meta)}
    assert len(prior) == len({k.split("|")[0] for k in prior}) == 420
    people = rows(OUT / "audit01/paired.jsonl")
    assert [x["id"] for x in people] == read(PANEL)["fit"]
    assert len(people) == 128 and all(prior[x["id"]] == x["q"] for x in people)
    result = {}
    for name, d in JOBS.items():
        p = d.parent / "plan.json"
        assert sha(p) == read(d / "payload/bind.json")["plan"]
        cfg = read(p)
        assert cfg["panel"] == sha(PANEL) and cfg["fit"] == 128
        assert cfg["lr"] == 5e-5 and cfg["batch"] == 4 and cfg["seed"] == 42
        payload = (d / "payload/learn.py").read_text("utf8")
        assert "torch.optim.AdamW(params, lr=5e-5, weight_decay=0)" in payload
        if name in ("a", "b"):
            assert cfg["kl_factor"] == cfg["ce"] == 0.5
            assert cfg["kl"] == "frozen SFT420 forward, first8 weight3, other1"
            assert 'bridge.loss_fn(y, ref, "forward")' in payload
            assert "check(torch.equal(before, tr.frozen(model, t, s).cpu())" in payload
            with zipfile.ZipFile(d / "payload/code.zip") as bundle:
                text = bundle.read(
                    "scripts/experiments/study_cards/bridge_opd.py"
                ).decode()
                body = text.split("def loss_fn(")[1].split("def run(")[0]
                assert all(
                    expr in body
                    for expr in (
                        "teacher.detach()",
                        "(t.exp() * (t - s)).sum(-1)",
                        "w[:8] = 3",
                        "(w * loss).sum() / w.sum()",
                    )
                )
        logs = rows(d / "result/steps.jsonl")
        assert len(logs) == 32
        assert all(
            x["updated"] and x["base_equal"] and x["grad"] > 0 and x["logit_delta"] > 0
            for x in logs
        )
        norms = read(d / "result/done.json")["norms"]
        assert len(norms) == 196 and min(x["frobenius"] for x in norms.values()) > 0
        result[name] = dict(
            plan=sha(p),
            lr=cfg["lr"],
            seed=cfg["seed"],
            steps=len(logs),
            min_grad=min(x["grad"] for x in logs),
            max_grad=max(x["grad"] for x in logs),
            nonzero_norms=len(norms),
        )
    return dict(
        training_id_source=str(meta),
        sha=sha(meta),
        pool=len(prior),
        matched=len(people),
        jobs=result,
    )


def verify():
    hashes = {}
    links = {}
    for file in (REPORT, SRC / "README.md"):
        fs = re.findall(r"\]\(([^()]+)\)", file.read_text("utf-8-sig"))
        assert len(fs) >= 10
        for f in fs:
            assert (file.parent / f).exists(), f
        links[file.name] = len(fs)
        hashes[file.name] = sha(file)
    for stage in STAGES:
        p = OUT / stage
        r = read(p / "status.json")
        assert r["status"] == "done" and r["api"] == r["steps"] == 0
        assert all(sha(p / f) == h for f, h in r["files"].items())
        hashes[stage] = sha(p / "status.json")

    md = REPORT.read_text("utf-8-sig")
    t = tables(md)
    s = read(OUT / "audit01/summary.json")
    v = read(OUT / "verify01/summary.json")
    g = s["groups"]
    for row, k in zip(t[0], ("continue", "demo", "a", "b"), strict=True):
        arm = s["inputs"]["arms"][k]
        assert numbers(row[2:]) == [
            arm["ce"],
            arm["direct_people"],
            arm["direct_positions"],
        ]
    for row, scope in zip(t[1], GROUPS, strict=True):
        assert numbers(row[1:]) == [
            g[scope][key]
            for key in ("total", "questions", "text", "text_questions", "image")
        ]
    for row, (scope, sid) in zip(t[2], ORDER, strict=True):
        names = "E D U P full part wrong_answer disclosed Pn".split()
        c = g[scope]["counts"][sid]
        assert numbers(row[1:]) == [g[scope]["text"]] + [c[name] for name in names]
    a = g["replaced"]
    classes = "EDUP"
    for row, k in zip(t[3][:4], classes, strict=True):
        assert row[0] == k and numbers(row[1:]) == [
            a["main_changes"].get(k + c, 0) for c in classes
        ] + [a["counts"]["old"][k]]
    assert numbers(t[3][-1][1:]) == [a["counts"]["new"][c] for c in classes] + [
        a["text"]
    ]
    cases = rows(OUT / "audit01/supplement.jsonl")
    risk = {z["i"]: z for z in cases if z["old_q"]}
    assert set(risk) == {78, 125, 107}
    for row, i in zip(t[4], (78, 125, 107), strict=True):
        item = risk[i]
        f = item["span"]
        status = "答对" if item["visible"].endswith("结果: 正确") else "答错"
        assert int(row[0]) == i and row[1] == item["q"] + "，" + (
            item["code"] or "含图未判"
        )
        assert row[2] == item["old_q"] + "，" + status
        assert row[3] == "“" + f["quote"] + "”"
        assert row[5] == f"{f['first']}–{f['last']}"
    refs = v["extra"]["refs"]
    assert refs["fallback"]["old"] == refs["fallback"]["new"]
    for row, (scope, sid) in zip(t[5], ORDER[:5], strict=True):
        z = refs[scope][sid]
        assert row[0].endswith(str(z["n"]))
        assert numbers(row[1:]) == [
            z[key]
            for key in (
                "explicit",
                "visible",
                "outside",
                "visible_digits",
                "outside_digits",
            )
        ]
        assert z["explicit"] == z["visible"] + z["outside"] - z["both"]

    assert [
        i["i"] for i in cases if i["side"] == "new" and i["i"] in (42, 103, 128)
    ] == [42, 42, 103, 103, 128]
    for z in cases:
        if z["side"] == "new" and z["i"] in (42, 103, 128):
            f = z["span"]
            assert f"{f['first']}–{f['last']}" in md and f["minimum"] > 0
            assert f["quote"].replace("“", "‘").replace("”", "’") in md
    for sid, n, m in (("old", 163, 35), ("new", 175, 42)):
        assert a["counts"][sid]["median_tokens"] == n
        assert a["counts"][sid]["above192"] == m
    assert a["counts"]["new"]["tokens_eos"] - a["counts"]["old"]["tokens_eos"] == 558
    for d in ("yes_to_no", "no_to_yes"):
        assert "、".join(map(str, a["changes"]["disclosed"][d])) in md
    assert a["changes"]["Pn"]["yes_to_no"] == [42, 103, 128]
    assert len(a["changes"]["Pn"]["no_to_yes"]) == 9
    z = v["extra"]["exclude_two_questions"]
    assert [
        z["n"],
        z["questions"],
        *[z["disclosures"][k]["disclosed"] for k in SIDES],
    ] == [68, 34, 7, 6]
    assert [30 % k for k in range(6, 10)] == [0, 2, 6, 3]
    assert [k for k in range(6, 10) if 35 % k == 5] == [6]
    assert [k for k in range(1, 18) if divmod(17, k) == (4, 1)] == [4]
    assert 48 // 4 == 12 and 2 + 10 == 12 and 11 > 10
    coins = ("1", "23", "145", "2345", "12345")
    assert all(len(set(z)) == i for i, z in enumerate(coins, 1))
    assert all("".join(coins).count(k) == 3 for k in "12345")
    return dict(
        hashes=hashes,
        links=links,
        rows=[len(a) for a in t],
        anchors=len(risk) + 5,
        training=archive_facts(),
        api=0,
        steps=0,
    )


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    result = verify()
    print(json.dumps(result, ensure_ascii=False))
    if sys.argv[1:]:
        (tag,) = sys.argv[1:]
        assert re.fullmatch("[a-z][a-z0-9_]+", tag)
        d = OUT / tag
        d.mkdir()
        dump(
            d / "config.json",
            dict(command=sys.argv, inputs=result["hashes"], python=sys.version),
        )
        dump(d / "summary.json", result)
        (d / "run.log").write_text(
            json.dumps(result, ensure_ascii=False) + "\n", encoding="utf8"
        )
        code = d / "code"
        code.mkdir()
        for file in (Path(__file__), REPORT, SRC / "README.md"):
            shutil.copyfile(file, code / file.name)
        dump(
            d / "status.json",
            dict(
                status="done",
                end=dt.datetime.now().astimezone().isoformat(),
                api=0,
                steps=0,
                files={
                    f.relative_to(d).as_posix(): sha(f)
                    for f in d.rglob("*")
                    if f.is_file()
                },
            ),
        )


if __name__ == "__main__":
    main()
