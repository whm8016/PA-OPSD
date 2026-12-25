"""Lock 128 train students. Official test messages contain only the original public data."""

import csv, subprocess, sys, shutil, traceback, random, json
import os, hashlib
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from ..qwen_md.prepare import (
    O,
    TABLE,
    TOK,
    PIN,
    encoded,
    sha,
    load,
    rows,
    save,
    line as line,
    result,
    LABELS as LABELS,
)

ROOT = O / "pedagogical_planning/structure128_20261220_r1"
LAST = O / "pedagogical_planning/qwen_md_20261219_r1/data04"
MATH = O / "structure420_20261219_r1/release/01_当前题.csv"
ARCH = O / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
DK = O / "official_opsd420_55053_20261209_r1/base_official_paced"
UP = ARCH / "upstream"
REV = "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
G = Path("outputs/longtutor_b1/official_ba40af3")
R = "判断两题的数学关系。先写同构、变式或步骤之一，再分行说明共同推理与本题的变化。同构表示关键关系和目标一致，变式须调整关系或所求，步骤仅能沿用局部操作。"
E = "选择更适合迁移完整解法的旧题。忽略学生答对与否，优先同构、其次变式、最后局部步骤。第一行写甲或乙，第二行写所选作答的对或错，随后说明共同推理和本题变化。"
S = "根据此前的学习状态与当前错题，在 Recall Failure、Conceptual Gap、Procedural Error、Transfer Deficit 中选择一项诊断。仅写英文标签。"


def official():
    for name in [
        "eval_ai_tutor.py",
        "compute_ai_tutor_eval_metrics.py",
        "openai_helper.py",
        "gpt_memory_diagnose.py",
    ]:
        assert (UP / name).read_bytes() == subprocess.check_output(
            ["git", "-C", "data/longtutor/repo", "show", REV + ":scripts/" + name]
        )
    sys.path.insert(0, str(UP))
    import eval_ai_tutor as e

    assert Path(e.__file__).resolve().parent == UP.resolve()
    return e


def ex(tok, i, task, prompt, parts):
    text = ""
    spans = []
    w = {}
    for k, v, z in parts:
        if k:
            assert v and k not in w
            spans.append((len(text), len(text) + len(v), k))
            w[k] = z
        text += v
    w["format"] = 1 - sum(w.values())
    enc = tok.encode(text, add_special_tokens=False)
    assert tok.decode(enc.ids) == text and w["format"] > 0
    mask = []
    for a, b in enc.offsets:
        fs = [k for x, y, k in spans if a < y and b > x]
        assert len(fs) <= 1
        mask.append(list(w).index(fs[0] if fs else "format"))
    mask.append(len(w) - 1)
    assert set(mask) == set(range(len(w))) and len(prompt) + len(mask) <= 32768
    return dict(
        i=i,
        task=task,
        prompt=prompt,
        fields=list(w),
        weights=w,
        tokens=enc.ids + [151645],
        mask=mask,
    )


def full(tok, i, prompt, g):
    ans = [v["answer"] for v in g["memory"]]
    target = dict(
        memory=[dict(id="Q" + str(j + 1), answer=v) for j, v in enumerate(ans)],
        **{k: g[k] for k in ("diagnosis", "reason", "strategy", "content")},
    )
    text = json.dumps(target, ensure_ascii=False)
    parts = []
    end = 0
    for k, v, z in [(f"Q{j + 1}", a, 0.115) for j, a in enumerate(ans)] + [
        (k, target[k], w)
        for k, w in zip(
            ["diagnosis", "reason", "strategy", "content"], [0.39, 0.09, 0.035, 0.09]
        )
    ]:
        s = json.dumps(v, ensure_ascii=False)
        t = text.index(s, end) + 1
        parts.extend([(None, text[end:t], 0), (k, s[1:-1], z)])
        end = t + len(s) - 2
    parts.append((None, text[end:], 0))
    return ex(tok, i, "official", prompt, parts)


def build(out):
    assert os.environ.get("PYTHONHASHSEED") == "0"
    e = official()
    assert (
        sha(ARCH / "base.jsonl") == load(DK / "settings.json")["pred"]
        and sha(ARCH / "gold.jsonl") == load(DK / "settings.json")["gold"]
    )
    assert (
        sha(DK / "official.metrics.jsonl")
        == "197a8a01b76e736fdab368f7e32d8e3d517a4b209a149bae647211f552d34ed7"
    )
    assert sha(TOK) == load(PIN)["verified"]["tokenizer.json"]
    meta = load(LAST / "verified.json")
    assert (
        sha(LAST / "local_only.jsonl") == meta["labels"]
        and sha(LAST / "public.jsonl") == meta["source"]
    )
    tok = Tokenizer.from_file(str(TOK))
    allr = list(rows(LAST / "local_only.jsonl"))
    assert len({r["id"].split("||")[0] for r in allr}) == 700
    rng = random.Random(42)
    fit = [r for r in allr if r["split"] == "fit"]
    rng.shuffle(fit)
    fit = fit[:128]
    hold = [r for r in allr if r["split"] == "hold"]
    dev = [r for r in allr if r["split"] == "dev"]
    assert len(hold) == 95 and len(dev) == 140 and all(r["i"] < 420 for r in fit + hold)
    seen = {r["q"] for r in fit}
    banned = {r["q"] for r in hold + dev}
    assert not seen & banned
    save(
        out / "panel.json",
        {
            k: [r["id"] for r in a]
            for k, a in [("fit", fit), ("hold", hold), ("dev", dev)]
        },
    )
    items = {r["q"]: r for r in rows(TABLE / "items.jsonl")}
    pairs = {
        (p["current"], p["old"]): p
        for p in rows(TABLE / "pairs.jsonl")
        if p["kind"] in ("同构", "变式", "步骤")
    }

    def body(q):
        r = items[q]
        return r["stem"] + " ".join(k + "." + str(v) for k, v in r["options"].items())

    def ok(q):
        return (
            not items[q]["blocked"]
            and not items[q]["images"]
            and "image_" not in body(q)
        )

    def record(v, gold):
        test.append({k: v[k] for k in ("i", "task", "prompt")})
        labels.append(dict(i=v["i"], task=v["task"], **gold))

    nl = (None, "\n", 0)

    def why(p):
        return [nl, ("shared", p["shared"], 0.22), nl, ("delta", p["delta"], 0.22)]

    math = []
    test = []
    labels = []
    students = []
    train = []
    trained = set()
    for j, ((q, o), p) in enumerate(pairs.items()):
        if not ok(q) or not ok(o):
            continue
        a = ex(
            tok,
            1000 + j,
            "relation",
            encoded(tok, R, "当前题\n" + body(q) + "\n旧题\n" + body(o)),
            [("kind", p["kind"], 0.5)] + why(p),
        )
        if q in seen and o not in banned:
            math.append(a)
            trained.update([q, o])
        elif q in {r["q"] for r in hold}:
            record(a, dict(current=q, old=o, target=p["kind"]))
    with MATH.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            q = r["题号"]
            if q in seen and ok(q) and r["核查"] == "本轮核对相符":
                math.append(
                    ex(
                        tok,
                        "q" + q,
                        "structure",
                        encoded(
                            tok,
                            "分三行写出本题的数学结构与条件、所求、关键推理。",
                            body(q),
                        ),
                        [
                            ("condition", r["结构与条件"], 0.3),
                            nl,
                            ("goal", r["所求"], 0.25),
                            nl,
                            ("reasoning", r["关键推理"], 0.4),
                        ],
                    )
                )
                trained.add(q)
    assert not trained & banned
    for r in fit + hold:
        q = r["q"]
        if not ok(q):
            continue
        slots = [
            x
            for x in r["slots"]
            if (q, x["q"]) in pairs
            and ok(x["q"])
            and (q not in seen or x["q"] not in banned)
        ]
        rank = lambda x: ["同构", "变式", "步骤"].index(pairs[q, x["q"]]["kind"])
        slots.sort(key=rank)
        if len(slots) < 2 or rank(slots[0]) == rank(slots[-1]):
            continue
        x, y = slots[0], slots[-1]
        p = pairs[q, x["q"]]
        for j, (a, b) in enumerate([(x, y), (y, x)]):
            ans = "甲乙"[j]
            render = lambda u: result(u) + " " + body(u["q"])
            v = ex(
                tok,
                r["i"],
                "choose" + str(j),
                encoded(
                    tok,
                    E,
                    "当前题\n" + body(q) + "\n甲 " + render(a) + "\n乙 " + render(b),
                ),
                [("choice", ans, 0.35), nl, ("outcome", result(x), 0.15)] + why(p),
            )
            if q in seen:
                math.append(v)
                trained.update([x["q"], y["q"]])
            else:
                record(
                    v,
                    dict(
                        current=q,
                        old=x["q"],
                        other=y["q"],
                        target=ans,
                        outcome=result(x),
                    ),
                )
    for v in labels:
        v["fresh"] = not {v["current"], v["old"], v.get("other")} & trained
    rng.shuffle(math)
    public = {
        r["i"]: r
        for r in rows(LAST / "public.jsonl")
        if r["i"] in {v["i"] for v in fit}
    }
    original = {
        e._sample_key(r): r
        for r in rows(G / "gold_inputs.jsonl")
        if str(r["uid"]) in {v["id"].split("||")[0] for v in fit}
    }
    gold = {
        r["_key"]: r
        for r in rows(G / "upstream/data/XES3G5M/human_an_updated.jsonl")
        if r["_key"] in original
    }
    for r in fit:
        i = r["i"]
        k = r["id"]
        g = gold[k]
        inp = original[k]
        assert g["diagnosis"] == r["diagnosis"] and len(inp["history_info"]) == 199
        query = {"_key": k, "memory": [dict(query=v["query"]) for v in g["memory"]]}
        pr = e._build_prompts(inp, query)
        assert e._build_prompts(inp, g) == pr and len(query["memory"]) == 3
        t = full(tok, i, encoded(tok, *pr), g)
        train.append(t)
        s = (
            tok.decode(public[i]["prompts"]["state"], skip_special_tokens=False)
            .split("<|im_start|>user\n")[1]
            .split("<|im_end|>")[0]
        )
        students.append(
            ex(
                tok,
                i,
                "state",
                encoded(tok, S, s),
                [("diagnosis", g["diagnosis"], 0.95)],
            )
        )
    ids = [r["id"] for r in dev]
    for filename in ["inputs", "gold", "base"]:
        z = list(rows(ARCH / (filename + ".jsonl")))
        assert len(z) == 140 and set(ids) == {v["_key"] for v in z}
    d = {v["_key"]: v for v in rows(ARCH / "gold.jsonl")}
    sizes = {}
    baseline = load(ARCH / "manifest.json")["prompt_sha256"]
    for v in rows(ARCH / "inputs.jsonl"):
        k = v["_key"]
        g = d[k]
        query = dict(_key=k, memory=[dict(query=x["query"]) for x in g["memory"]])
        assert (
            e._sample_key(v) == k
            and len(v["history_info"]) == 199
            and e._build_prompts(v, g) == e._build_prompts(v, query)
        )
        sizes[k] = len(encoded(tok, *e._build_prompts(v, query)))
        assert (
            hashlib.sha256(
                json.dumps(e._build_prompts(v, query), ensure_ascii=False).encode()
            ).hexdigest()
            == baseline[k]
        )
    assert max(sizes.values()) + 3000 <= 32768
    for name, ls in [
        ("math", math),
        ("hold", test),
        ("answers", labels),
        ("students", students),
        ("train", train),
        ("sizes", sizes),
    ]:
        save(out / (name + ".json"), ls)
    stats = dict(
        revision=REV,
        train=Counter(r["diagnosis"] for r in fit),
        questions=len(seen),
        math=Counter(v["task"] for v in math),
        hold=Counter(v["task"] for v in test),
        fresh=Counter(v["task"] for v in labels if v["fresh"]),
        dev=140,
        train_max=max(len(x["prompt"]) + len(x["tokens"]) for x in train),
        dev_max=max(sizes.values()),
        cluster_dev=len(
            set(r["cluster"] for r in fit) & set(r["cluster"] for r in dev)
        ),
        sources={
            str(f): sha(f)
            for f in [
                MATH,
                TABLE / "pairs.jsonl",
                TABLE / "items.jsonl",
                LAST / "local_only.jsonl",
                LAST / "public.jsonl",
                G / "gold_inputs.jsonl",
                G / "upstream/data/XES3G5M/human_an_updated.jsonl",
                ARCH / "inputs.jsonl",
                ARCH / "gold.jsonl",
                ARCH / "base.jsonl",
                DK / "official.metrics.jsonl",
                *UP.glob("*.py"),
            ]
        },
        files={f.name: sha(f) for f in out.iterdir()},
    )
    save(out / "verified.json", stats)
    print({k: v for k, v in stats.items() if k not in ["sources", "files"]})


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        build(out)
    except Exception:
        (out / "failed.txt").write_text(traceback.format_exc(), "utf8")
        raise
