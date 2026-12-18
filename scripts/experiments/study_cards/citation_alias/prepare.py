"""Build four public prompts per mixed-outcome student. Keep the answer key local."""

import json
import random
import re
import sys
import tarfile
from pathlib import Path

from tokenizers import Tokenizer

from ..lesson_rank.pack import OLD, ROOT, extract, fields, load, read, sha, write
from ..number_cause.prepare import prompt

PACK = ROOT / "lesson_rank_20261216_r1/pack01"
PIN = ROOT / "number_cause_20261216_r1"
TOK = Path(".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json")
NAMES = ("G", "W", "N", "R")
BATCH = 2
LIMIT = 64


def rename(s, src, dst):
    before = f"[{src}]\n"
    assert before in s
    return s.replace(before, f"[{dst}]\n", 1).replace(
        "question_" + src + "-image_", "question_" + dst + "-image_"
    )


def render(head, card, end):
    return (
        head
        + "学情记录\n"
        + json.dumps(card, ensure_ascii=False)
        + "\n预测诊断："
        + end
    )


def build():
    assert __debug__
    tok = Tokenizer.from_file(str(TOK))
    digits = tok.encode("0123456789", add_special_tokens=False).ids
    assert len(digits) == 10
    pub = read(PACK / "public.jsonl")
    assert sha(PACK / "public.jsonl") == load(PACK / "manifest.json")["dev"]
    src = OLD / "uniform/generate/responses.jsonl"
    assert sha(src) == load(PACK / "manifest.json")["sources"]["uniform"]["dev"]
    answers = read(src)
    raw = read(ROOT / "gold_evidence_first/inputs_v1/dev_prompts.jsonl")
    order = load(ROOT / "grounded_order_20261216_r1/manifest.json")
    rng = random.Random(42)
    reverse = [False, True] * 55
    low = [False, True] * 55
    rng.shuffle(reverse)
    rng.shuffle(low)
    data = []
    for row, old, person, choice in zip(pub, answers, raw, order, strict=True):
        assert row["id"] == old["id"] == person["sample_id"] == choice["id"]
        chat = row["public"]
        q = extract(chat)[0]
        assert prompt(tok, chat) == old["prompt"]
        h, c, end = fields(chat[1]["content"])
        assert render(h, c, end) == chat[1]["content"]
        records = c["可引用历史"]
        by_id = {r.splitlines()[0][1:-1]: r for r in records}
        good = {k for k, t in by_id.items() if t.endswith("结果: 正确") and k != q}
        bad = {k for k, t in by_id.items() if t.endswith("结果: 错误") and k != q}
        e = choice["edit"]
        if not e:
            continue
        assert len(by_id) == len(records) and good and bad
        g, w = e["success"], e["wrong"]
        assert g in good and w in bad
        i, j = e["a"], e["b"]
        assert i == 0 and records[i] == by_id[g] and records[j] == by_id[w]
        hist = person["messages"][1]["content"].split("### CURRENT QUESTION")[0]
        ids = re.findall(r"(?m)^\[(\d+)\]\r?$", hist)
        assert len(ids) == 199 and set(by_id) <= set(ids)
        banned = {int(z) // 10 for z in ids + [q]}
        options = sorted(
            set(range(10 ** (len(q) - 2), min(10 ** (len(q) - 1), 730))) - banned
        )
        high = 10 * rng.choice(options)
        a, b = rng.choice([(i, i + d) for d in [4, 6] for i in range(9 - d)])
        index = len(data)
        u, v = (high + a, high + b) if low[index] else (high + b, high + a)
        current = {"G": str(u + 1), "W": str(v + 1), "N": str((u + v) // 2), "R": q}
        target = {g: str(u), w: str(v)}
        rec = list(records)
        if reverse[index]:
            rec[i], rec[j] = rec[j], rec[i]
        new = [
            rename(t, k, target[k]) if k in target else t
            for t in rec
            for k in [t.splitlines()[0][1:-1]]
        ]
        raws = {}
        vectors = {}
        for condition, number in current.items():
            real = condition == "R"
            shown = rec if real else new
            body = h if real else rename(h, q, number)
            c2 = {**c, "可引用历史": shown}
            message = render(body, c2, end)
            assert fields(message) == (body, c2, end)
            if not real:
                assert rename(body, number, q) == h
                assert [
                    rename(t, str(target[k]), k) if k in target else t
                    for t, r in zip(shown, rec, strict=True)
                    for k in [r.splitlines()[0][1:-1]]
                ] == rec
            raws[condition] = message
            vectors[condition] = prompt(
                tok, [chat[0], {"role": "user", "content": message}]
            )
        assert len({len(vectors[k]) for k in "GWN"}) == 1
        diffs = [
            l
            for l, vals in enumerate(zip(*(vectors[k] for k in "GWN"), strict=True))
            if len(set(vals)) > 1
        ]
        assert len(diffs) == 1 + h.count("question_" + q + "-image_")
        assert all(
            vectors[k][l] == digits[int(current[k][-1])] for l in diffs for k in "GWN"
        )
        conditions = list(NAMES)
        rng.shuffle(conditions)
        meta = {
            "id": row["id"],
            "qid": q,
            "good": sorted(good),
            "bad": sorted(bad),
            "success": g,
            "wrong": w,
            "map": target,
            "current": current,
            "diffs": diffs,
            "reverse": reverse[index],
            "low": low[index],
            "no_image": "question_" not in h,
            "order": conditions,
            "old_q_on_card": q in by_id,
            "positions": [i, j],
        }
        data.append(
            (
                meta,
                {"id": row["id"], "prompts": raws},
                {"ids": [vectors[k] for k in conditions]},
            )
        )
    assert len(data) == 110 and len({v[0]["qid"] for v in data}) == 76
    data.sort(key=lambda v: max(map(len, v[2]["ids"])))
    data = data[54:56] + data[:54] + data[56:]
    return zip(*data, strict=True)


def run(out):
    key, texts, cases = map(list, build())
    folder = out / "packet"
    folder.mkdir()
    write(out / "key.jsonl", key)
    write(out / "messages.jsonl", texts)
    write(folder / "inputs.jsonl", cases)
    for k in ["base_verification.json", "provenance.py"]:
        f = PIN / "packet" / k
        assert sha(f) == load(PIN / "packet.json")["files"][k]
        (folder / k).write_bytes(f.read_bytes())
    (folder / "forward.py").write_bytes(
        Path(__file__).with_name("forward.py").read_bytes()
    )
    arm = load(PIN / "packet/config.json")["arms"]["uniform"]
    assert arm["adapter"] == sha(OLD / "uniform/adapter/adapter_model.safetensors")
    cfg = {
        "n": 110,
        "batch_people": BATCH,
        "limit": LIMIT,
        "inputs": sha(folder / "inputs.jsonl"),
        "arm": arm,
        "seed": 42,
    }
    (folder / "config.json").write_text(json.dumps(cfg, indent=2), "utf8")
    files = {p.name: sha(p) for p in folder.iterdir()}
    checks = out / "files.sha"
    checks.write_text(
        "".join(v + "  " + k + "\n" for k, v in files.items()), "ascii", newline="\n"
    )
    with tarfile.open(out / "packet.tgz", "x:gz") as tar:
        tar.add(checks, arcname=checks.name)
        for k in files:
            tar.add(folder / k, arcname=k)
    info = {
        "files": files,
        "sha256": sha(out / "packet.tgz"),
        "local": {f: sha(out / f) for f in ["key.jsonl", "messages.jsonl", "预案.md"]},
        "prepare": sha(Path(__file__)),
        "tokenizer": sha(TOK),
    }
    (out / "packet.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), "utf8"
    )
    print(
        cfg,
        sum(z["no_image"] for z in key),
        max(len(x) for r in cases for x in r["ids"]),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
