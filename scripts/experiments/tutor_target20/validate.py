"""Independent denominator, positional and identity checks on the locked training review."""

import csv
import json
import re
import shutil
import subprocess
from collections import Counter

from tokenizers import Tokenizer

from ..dk_teacher128 import BASE, card, dump, header, lines, qid, read, rows, sha
from .__main__ import JOBS, OUT, RULE, SRC, TOK, checked
from .compare import replay, stats_table
from .review import locked
from .witness import answers


def expect_reject(test):
    try:
        test()
    except (AssertionError, ValueError):
        return True
    raise AssertionError("Corrupted fixture was accepted")


def confirm_target(person, x, pure, joint, tk):
    assert x["id"] == pure["id"] == joint["id"] == person["id"]
    assert (
        x["content"] == person["text"]
        and pure["response"] == x["content"] + "<|im_end|>"
    )
    assert pure["prompt"] == joint["prompt"]
    expected = tk.encode(person["text"], add_special_tokens=False).ids + [151645]
    assert pure["tokens"] == joint["gold"] == expected
    assert joint["keep"] == [1] * len(expected)
    assert len(joint["ce_gradient"]) == len(expected) and min(joint["ce_gradient"]) > 0


def probes(deck, labels, bind, tk):
    x = bind[41]
    target = dict(x["new"], id=x["id"])
    p = rows(JOBS["demo"] / "payload/fit.jsonl")[41]
    a = rows(JOBS["demo"] / "result/rollouts.jsonl")[41]
    b = rows(JOBS["b"] / "result/rollouts.jsonl")[41]
    confirm_target(target, p, a, b, tk)

    class Fake:
        def __init__(self, content):
            self.content = content

        def read_text(self, encoding):
            return self.content

    source = checked(labels, "review.tsv").read_text("utf8")
    result = {}
    for name, mod in (
        ("student", dict(b, id="wrong")),
        ("missing_eos", dict(b, gold=b["gold"][:-1])),
        ("shifted_logit_gt", dict(b, gold=b["gold"][1:] + b["gold"][:1])),
        ("wrong_field", dict(b, gold=b["tokens"])),
        ("zero_signal", dict(b, ce_gradient=[0, *b["ce_gradient"][1:]])),
        ("masked", dict(b, keep=[0, *b["keep"][1:]])),
    ):
        result[name] = expect_reject(lambda: confirm_target(target, p, a, mod, tk))
    for name, t in (
        ("wrong_deck", source.replace("# ", "# ff", 1)),
        ("cut_tail", "\n".join(source.splitlines()[:-1])),
        ("misnumbered", source.replace("\n2\t", "\n4\t", 1)),
        ("quote", source.replace("30除以人数，余数应该是5", "未出现的引文", 1)),
        ("illegal_answer", source.replace("\tDc\t", "\tDn\t", 1)),
    ):
        result[name] = expect_reject(lambda: locked(deck, Fake(t)))
    return result


def exact_rows(bind, tk):
    f0 = rows(JOBS["continue"] / "payload/fit.jsonl")
    f1 = rows(JOBS["demo"] / "payload/fit.jsonl")
    other = {key: rows(p / "result/rollouts.jsonl") for key, p in JOBS.items()}
    idx = {key: rows(p / "result/steps.jsonl") for key, p in JOBS.items()}
    pins = {}
    implied = []
    for k, p in JOBS.items():
        b = read(p / "payload/bind.json")
        r = read(p / "result/done.json")
        assert r["params"] == 392 and r["steps"] == 32 and r["seed"] == 42
        source = (p / "payload/learn.py").read_text("utf8")
        assert r["teacher"] == BASE
        if k in ("continue", "demo"):
            assert b["parent"] == BASE and "sft420" in source and "tr.step" in source
        else:
            assert b["start"] == r["parent"] != BASE and r["lr"] == 0.00005
            assert (
                "0.5 * (ce * mask).mean()" in source
                and "(ce / len(rows)).backward()" in source
            )
            assert 'learn.step(net,tok,fit[i:i+4],"uniform"' in (
                p / "payload/gpu.py"
            ).read_text("utf8")
        pins[k] = dict(
            start=b.get("parent", b.get("start")),
            teacher=r["teacher"],
            params=r["params"],
            lr=r.get("lr"),
            seed=r["seed"],
            steps=r["steps"],
        )
    assert pins["a"]["start"] == pins["b"]["start"]
    for i, (x, a, b) in enumerate(zip(bind, f0, f1, strict=True)):
        assert x["i"] == i + 1 and x["step"] == i // 4 + 1 and x["q"] == qid(a)
        assert (
            x["text_only"] == ("image_" not in header(a)) and a["public"] == b["public"]
        )
        allowed = {s.splitlines()[0][1:-1] for s in card(a)["可引用历史"]}
        z = dict(i=i + 1, q=x["q"], replaced=x["replaced"], card=sorted(allowed))
        for side, f, only, extra in (
            ("old", a, "continue", "a"),
            ("new", b, "demo", "b"),
        ):
            item = x[side]
            pure = other[only][i]
            joint = other[extra][i]
            confirm_target(dict(item, id=x["id"]), f, pure, joint, tk)
            if i % 4 == 0:
                assert len(idx[only][i // 4]["direct_grad"]) == len(joint["gold"])
                assert idx[extra][i // 4]["direct_grad"] == joint["kl_gradient"]
            actual = {
                s.strip("[【 ]】")
                for s in re.findall(r"[\[【] *[0-9]+ *[\]】]", f["content"])
            } - {x["q"]}
            assert set(item["refs"]) == actual
            direct = item["excerpt_position"]
            if direct:
                assert direct["quote"] == item["label"]["excerpt"]
                first = direct["first"] - 1
                end = direct["last"]
                assert (
                    direct["token_ids"] == joint["gold"][first:end]
                    and direct["ce_logits_norm"] == joint["ce_gradient"][first:end]
                )
            spans = []
            encoded = tk.encode(f["content"], add_special_tokens=False)
            for match in re.finditer(r"[\[【] *([0-9]+) *[\]】]", f["content"]):
                num = match[1]
                if num == x["q"]:
                    continue
                pos = [
                    k + 1
                    for k, (l, r) in enumerate(encoded.offsets)
                    if l < match.end(1) and r > match.start(1)
                ]
                assert tok_text(tk, encoded.ids, pos) == num
                spans.append(dict(q=num, visible=num in allowed, positions=pos))
            z[side] = dict(
                any=bool(actual),
                outside=sorted(actual - allowed),
                visible=sorted(actual & allowed),
                numeric_spans=spans,
            )
        implied.append(z)
    return pins, implied


def tok_text(tk, ids, pos):
    return tk.decode([ids[i - 1] for i in pos], skip_special_tokens=False)


def sensitivity(bind, refs):
    results = {}
    for g in ("all", "replaced", "fallback"):
        rows_here = [
            x for x in refs if g == "all" or (g == "replaced") == x["replaced"]
        ]
        scopes = {}
        results[g] = scopes
        for k in ("old", "new"):
            c = [x[k] for x in rows_here]
            spans = [s for r in c for s in r["numeric_spans"]]
            scopes[k] = dict(
                n=len(c),
                explicit=sum(x["any"] for x in c),
                outside=sum(bool(x["outside"]) for x in c),
                visible=sum(bool(x["visible"]) for x in c),
                both=sum(bool(x["outside"] and x["visible"]) for x in c),
                outside_digits=sum(
                    len(s["positions"]) for s in spans if not s["visible"]
                ),
                visible_digits=sum(len(s["positions"]) for s in spans if s["visible"]),
            )
    changed = [x for x in bind if x["text_only"] and x["replaced"]]
    remaining = [x for x in changed if x["q"] not in ("3817", "1120")]
    assert len(changed) == 73 and len(remaining) == 68

    def count(z):
        return {
            side: {
                f: sum(x[side]["metrics"][f] for x in z)
                for f in ("disclosed", "full", "part")
            }
            for side in ("old", "new")
        }

    return dict(
        refs=results,
        exclude_two_questions=dict(
            n=len(remaining),
            questions=len({x["q"] for x in remaining}),
            disclosures=count(remaining),
            excluded=[x["i"] for x in changed if x not in remaining],
        ),
    )


def run(dest, deck, labels, audit):
    checks = {}
    for stage in ("seal01", deck, "witness01", labels, audit):
        r = read(OUT / stage / "status.json")
        assert r["status"] == "done" and r["api"] == 0 and r["steps"] == 0
        assert all(sha(OUT / stage / f) == h for f, h in r["files"].items())
        cfg = read(OUT / stage / "config.json")
        assert cfg["rule"] == sha(RULE)
        assert all(sha(SRC / f) == h for f, h in cfg["code"].items())
        checks[stage] = sha(OUT / stage / "status.json")
    assert answers() == read(checked("witness01", "answers.json"))
    s, bind, cases, table = replay(deck, labels)
    assert read(checked(audit, "summary.json")) == s
    assert (
        rows(checked(audit, "paired.jsonl")) == bind
        and rows(checked(audit, "supplement.jsonl")) == cases
    )
    for f, data in (("by_question.csv", table), ("counts.csv", stats_table(s))):
        with checked(audit, f).open(encoding="utf-8-sig", newline="") as fp:
            assert list(csv.DictReader(fp)) == [
                {k: "" if v is None else str(v) for k, v in x.items()} for x in data
            ]
    tk = Tokenizer.from_file(str(TOK))
    runs, refs = exact_rows(bind, tk)
    lines(dest / "explicit_refs.jsonl", refs)
    extra = sensitivity(bind, refs)
    tests = probes(deck, labels, bind, tk)
    for group, part in s["groups"].items():
        rr = [
            x for x in bind if group == "all" or (group == "replaced") == x["replaced"]
        ]
        for sid in ("old", "new"):
            k = Counter(x[sid]["code"] for x in rr)
            a = part["counts"][sid]
            assert len(rr) == part["total"] and k[None] == part["image"]
            assert [
                sum(n for key, n in k.items() if key and key[0] == z) for z in "EDUP"
            ] == [a[z] for z in "EDUP"]
            assert [
                sum(n for key, n in k.items() if key and key[1] == z) for z in "cfw"
            ] == [a[z] for z in ("full", "part", "wrong_answer")]
            assert a["explicit_other_qid"] == extra["refs"][group][sid]["explicit"]
    page = checked(audit, "训练参考稿逐人核对.html")
    script = SRC / "check_page.js"
    shutil.copyfile(script, dest / "check_page.js")
    child = subprocess.run(
        ["node", str(script), str(page.parent)],
        check=True,
        capture_output=True,
        encoding="utf8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    qa = json.loads(child.stdout)
    result = dict(
        verified=checks,
        refs=sha(dest / "explicit_refs.jsonl"),
        runs=runs,
        extra=extra,
        tests=tests,
        qa=qa,
        api=0,
        updates=0,
    )
    dump(dest / "summary.json", result)
    print("verified", list(checks), "negative controls", len(tests), qa)
    print("reference counts", extra["refs"])
