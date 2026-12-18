"""Offline comparison of the 23 training cases. No model, web assets or external requests."""
import json
from collections import defaultdict

from .common import checked, data, dump
from tokenizers import Tokenizer
from .panel import ARMS, TOKENIZER
from ...tutor_repair.task import H, split


def run(out, panel, reading, positions, candidate, scores):
    files = {}

    def load(folder, name):
        path = checked(folder, name)
        files[f"{folder}/{name}"] = data.digest(path)
        return data.read_jsonl(path) if name.endswith(".jsonl") else data.read_json(path)

    cases = load(panel, "samples.jsonl")
    notes = load(reading, "paired.jsonl")
    totals = load(reading, "results.json")["all"]["totals"]
    demo = {x["i"]: x for x in load(candidate, "demonstrations.jsonl")}
    tasks = {(r["i"], r["order"], r["arm"]): r for r in load(panel, "tasks.jsonl")}
    marks = {(r["i"], r["order"]): r["positions"] for r in load(positions, "samples.jsonl")}
    tokens = defaultdict(list)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    pending = []
    decoded = ''
    for t in load(positions, "tokens.jsonl"):
        row = tokens[(t["i"], t["order"])]
        assert t["pos"] == len(row)
        # Some generated tokens split the bytes of a Chinese character. Keep its
        # true positions and display the character when the bytes are complete.
        if not row:
            assert not pending
        pending.append(t["token"])
        part = tokenizer.decode(pending, skip_special_tokens=False)
        text = part.rstrip("\ufffd")
        assert text.startswith(decoded)
        row.append([text[len(decoded):], round(t["own_raw_kl"], 7), int(t["argmax_raw"] != t["argmax_own"])])
        if text == part:
            pending.clear()
            decoded = ""
        else:
            decoded = text
    assert not pending
    metrics = load(scores, "summary.json")["all"]
    payload = []
    lookup = {(r["i"], r["order"], r["arm"]): r for r in notes}
    assert len(tasks) == len(lookup) == len(notes) == 184
    for item in cases:
        i = item["i"]
        case = {k: item[k] for k in ("i", "q", "source", "prediction", "visible", "results", "changed",
                                    "live3_update", "donor", "base")}
        case["example"] = demo[i]["demonstration"]
        for order in ("forward", "reverse"):
            at = (i, order)
            output = dict(marks=marks[at], tokens=tokens[at])
            for arm in ARMS:
                key = (i, order, arm)
                reply = lookup[key]
                assert reply["q"] == item["q"] and reply["results"] == item["results"]
                question, card, tail = split(tasks[key])
                assert card[H] == (item["visible"] if order == "forward" else item["visible"][::-1])
                assert question == item["source"] and tail.splitlines()[0] == item["prediction"]
                strategy = tail.splitlines()[1].split("：")[1]
                assert strategy == case.setdefault("strategy", strategy)
                if "数学关系" in card:
                    assert card["数学关系"] == case.setdefault("math", card["数学关系"])
                if "备课建议" in card:
                    assert card["备课建议"] == case.setdefault("advice_"+arm, card["备课建议"])
                output[arm] = {k: reply[k] for k in ("draft", "ended", "reader_bits", "pass_all", "reason",
                                                      "ref", "exact_fact", "kind", "num")}
                assert (reply["reader_bits"] == "111111") == reply["pass_all"]
            assert len(output["tokens"]) > output["marks"]["start"] + 15
            display = "".join(t[0] for t in output["tokens"])
            assert display.removesuffix("<|im_end|>").removesuffix("<|endoftext|>") == output["raw"]["draft"]
            case[order] = output
        payload.append(case)
    assert len(cases) == len(payload) == len(demo) == 23
    assert set(totals) == {order+"_"+k for order in ("forward", "reverse") for k in ARMS}
    for key, t in totals.items():
        o, a = key.split("_")
        assert t["pass_all"] == sum(r[o][a]["pass_all"] for r in payload)
    info = dict(rows=payload, totals={k: v["pass_all"] for k, v in totals.items()}, history=metrics["n"],
                loss={k: round(metrics["metrics"][k]["logloss"], 4) for k in ("A", "global", "window")})
    serial = json.dumps(info, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert not any(r["id"] in serial for r in cases)
    template = (out/"code"/"viewer.html").read_text(encoding="utf8")
    assert template.count("__PAYLOAD__") == 1
    name = out/"逐稿对照.html"
    name.write_text(template.replace("__PAYLOAD__", serial.replace("<",r"\u003c")), encoding="utf8")
    dump(out/"receipt.json", dict(files=files, students=len(cases), drafts=len(notes), prefix=len(marks),
        token_count=sum(map(len,tokens.values())), html_sha=data.digest(name), api=0))
    print(name, data.digest(name))
