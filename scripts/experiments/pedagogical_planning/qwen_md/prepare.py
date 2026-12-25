"""Build paired Qwen prompts from public records before joining training-only relation reviews."""

import hashlib, json, random, re, sys, shutil, traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from tokenizers import Tokenizer

O = Path("outputs/pa_opsd")
BASE = O / "gold_evidence_first/inputs_v1"
STATE = O / "student_state_research/20261218_r1/handoff03/release"
TABLE = O / "transfer420_20261219_r1/build03/teacher_only"
PRIOR = O / "pedagogical_planning/transfer_scope_20261219_r1"
PIN = O / "math_state_20261218_r1/autodl01/pin.json"
TOK = Path("data/models/qwen2.5-7b-instruct-a09a354/tokenizer.json")
LABELS = ["Recall Failure", "Conceptual Gap", "Procedural Error", "Transfer Deficit"]
D = """判断当前错题。挑选一条数学解法同构或变式的异题作证据，优先同构、稳定答对、近期证据。答错也可供对照，不能说成成功。只共享题型标签或个别步骤不足以类比。图缺失时谨慎。无可靠候选填无。
诊断选一类：Recall Failure 曾会但遗忘，Conceptual Gap 概念未掌握，Procedural Error 理解但步骤或计算出错，Transfer Deficit 已有知识没能迁移到新情境。证据不足不能单独决定诊断。
仅输出两行，第一行依次写候选字母、关系（同构或变式）、该次作答结果（对或错），用空格分隔。无证据只写无。第二行写英文诊断。"""
M = """根据给定的作答记录回答三个问题，编号仅供定位。没有证据或前提不成立写 Unknown。只输出含三个字符串的 JSON 数组，严格按提问顺序。"""


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text("utf8"))


def rows(p):
    with p.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def save(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), "utf8")


def line(f, r):
    print(json.dumps(r, ensure_ascii=False), file=f)


def dt(e):
    return datetime.fromisoformat(e["time"])


def code(i):
    return chr(65 + i)


def result(e):
    return "对" if e["ok"] else "错"


def body(e):
    return (
        re.sub(r"question_\d+-image_\d+", "[图]", e["body"])
        .replace("$", "")
        .replace("\n", " ")
    )


def evidence(h, s):
    cur = h[-1]
    earlier = [(j, e) for j, e in enumerate(h[:-1], 1) if dt(e) < dt(cur)]
    assert len(earlier) == s["prefix_size"]
    pool = {}
    for (j, e), v in zip(earlier, s["evidence"], strict=True):
        assert (j, e["q"], dt(e), e["ok"]) == (
            v["pos"],
            v["q"],
            datetime.fromisoformat(v["t"]),
            v["correct"],
        )
        if e["q"] == cur["q"]:
            continue
        pool[e["q"]] = (j, e, v["relations"])

    def rank(r):
        j, e, rel = r
        return (len(set(e["tags"]) & set(cur["tags"])), j)

    def grams(e):
        x = re.sub(r"[0-9.]+", "#", body(e).split(":", 1)[-1])
        return set(zip(x, x[1:]))

    query = grams(cur)

    def textscore(r):
        g = grams(r[1])
        return (len(g & query) / max(1, len(g | query)), r[0])

    order = sorted(pool.values(), key=rank, reverse=True)
    combined = (
        order[:6]
        + sorted(order, key=textscore, reverse=True)[:6]
        + sorted(order, reverse=True)[:6]
    )
    picked = sorted({r[0]: r for r in combined}.values())
    visible = []
    hidden = []
    for i, (j, e, rel) in enumerate(picked):
        visible.append(
            f"{code(i)} {e['time']} {result(e)} {'/'.join(e['tags'])} {body(e)}"
        )
        hidden.append(dict(code=code(i), q=e["q"], pos=j, ok=e["ok"], time=e["time"]))
    facts = []
    for k, title in [
        ("overall", "总体初答"),
        ("recent3", "近期三批"),
        ("same_question", "原题"),
        ("same_cluster", "同簇"),
        ("full_path", "同路径"),
        ("subject_path", "同知识路径"),
        ("operation", "同操作"),
        ("same_condition_role", "同条件和角色"),
        ("different_condition", "变条件"),
        ("different_role", "变角色"),
        ("strict_transfer", "严格迁移匹配"),
    ]:
        u = s["channels"][k]
        n = u["n_events"]
        if n:
            facts.append(f"{title} {u['n_correct']}/{n} ({u['n_batches']}批)")
    related = [
        f"{code(i)} " + ",".join(x for x in rel if x not in ("overall", "recent3"))
        for i, (_, _, rel) in enumerate(picked)
        if set(rel) - {"overall", "recent3"}
    ]
    extra = (
        "历史统计为正确次数/次数，未覆盖不表示不会。"
        + "；".join(facts)
        + "\n匹配线索 "
        + "；".join(related)
    )
    prompt = "\n".join(
        ["历史候选"]
        + visible
        + [f"当前 {cur['time']} 错 {'/'.join(cur['tags'])} {body(cur)}"]
    )
    return {"raw": prompt, "state": prompt + "\n" + extra}, hidden


def memory(h, qs, i):
    # The recorded prefix (including ties) is the object of the factual queries.
    order = list(range(3))
    random.Random(42 + i).shuffle(order)
    text = " ".join(qs)
    ids = set(re.findall(r"\d+", text))
    tags = set(h[-1]["tags"])
    keep = [
        (j, e)
        for j, e in enumerate(h)
        if e["q"] in ids or tags.intersection(e["tags"]) or j >= 196
    ]
    lines = [
        f"[{e['q']}] {e['time']} {result(e)} {'/'.join(e['tags'])} {body(e)}"
        for j, e in keep
    ]
    return "\n".join(lines + ["问题"] + [qs[j] for j in order]), order


def targets(slot, sel, pairs):
    eligible = set(sel["eligible"])
    others = set(sel["other_outcomes"])
    valid = []
    for x in slot:
        k = x["q"]
        if k not in eligible | others:
            continue
        kind = pairs[sel["current"], k]
        if kind == "步骤" and k in others:
            continue
        assert kind in ("同构", "变式")
        if k in eligible:
            assert x["ok"]
        valid.append(
            (
                k in eligible,
                kind == "同构",
                x["pos"],
                k,
                x["code"] + " " + kind + " " + result(x),
            )
        )
    valid.sort(reverse=True)
    return [v[-1] for v in valid]


def encoded(tok, system, user):
    p = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(p, add_special_tokens=False).ids
    assert ids.count(151644) == 3 and ids.count(151645) == 2
    return ids


def run(out):
    paths = [
        BASE / "manifest.json",
        STATE / "manifest.json",
        TABLE / "train420.jsonl",
        TABLE / "pairs.jsonl",
        PRIOR / "d02/samples.jsonl",
        PRIOR / "data01/public.jsonl",
        PRIOR / "data01/samples.jsonl",
        PIN,
        TOK,
    ]
    m = load(BASE / "manifest.json")
    for n in ["sft_memory_first", "dev_prompts", "dev_references", "stage2"]:
        f = BASE / (n + ".jsonl")
        assert sha(f) == m["files"][f.name]
        paths.append(f)
    for n, digest in load(STATE / "manifest.json")["sha256"].items():
        assert sha(STATE / n) == digest
    assert sha(TOK) == load(PIN)["verified"]["tokenizer.json"]
    save(
        out / "config.json",
        dict(inputs={str(p): sha(p) for p in paths}, seed=42, fold=0, api=0),
    )
    tok = Tokenizer.from_file(str(TOK))
    sel = list(rows(TABLE / "train420.jsonl"))
    pairs = {(a["current"], a["old"]): a["kind"] for a in rows(TABLE / "pairs.jsonl")}
    folds = list(rows(PRIOR / "d02/samples.jsonl"))[:420]
    assert len(sel) == len(folds) == 420 and len(pairs) == 931
    states = {v["sample_id"]: v for v in rows(STATE / "states.jsonl")}
    refs = (
        list(rows(BASE / "sft_memory_first.jsonl"))
        + list(rows(BASE / "stage2.jsonl"))
        + list(rows(BASE / "dev_references.jsonl"))
    )
    counts = Counter()
    splits = {}
    people = set()
    lengths = Counter()
    with (
        (out / "public.jsonl").open("x", encoding="utf8") as a,
        (out / "local_only.jsonl").open("x", encoding="utf8") as b,
    ):
        for i, (meta, v, r) in enumerate(
            zip(
                rows(PRIOR / "data01/samples.jsonl"),
                rows(PRIOR / "data01/public.jsonl"),
                refs,
                strict=True,
            )
        ):
            sid = v["id"]
            s = states[sid]
            h = v["hist"]
            cur = h[-1]
            user = sid.split("||")[0]
            assert (
                len(h) == 200
                and user not in people
                and sid == r["sample_id"] == meta["id"]
            )
            people.add(user)
            assert cur["q"] == s["current_question_id"] == meta["qid"] and dt(
                cur
            ) == datetime.fromisoformat(s["cutoff"])
            assert not cur["ok"] and all(dt(e) <= dt(cur) for e in h)
            views, slots = evidence(h, s)
            mem, order = memory(h, meta["qs"], i)
            prompts = {k: encoded(tok, D, t) for k, t in views.items()}
            prompts["memory"] = encoded(tok, M, mem)
            for k, p in prompts.items():
                lengths[k] = max(lengths[k], len(p))
                assert len(p) + 512 <= 32768
            line(a, dict(i=i, prompts=prompts))
            gold = (
                r["target"]
                if "target" in r
                else json.loads(r["messages"][2]["content"])
            )
            assert gold["diagnosis"] in LABELS and [
                x["id"] for x in gold["memory"]
            ] == ["Q1", "Q2", "Q3"]
            split = meta["split"]
            valid = None
            if i < 420:
                assert (
                    sid == sel[i]["sample_id"] == folds[i]["id"]
                    and cur["q"] == sel[i]["current"]
                )
                split = "hold" if folds[i]["fold"] == 0 else "fit"
                valid = targets(slots, sel[i], pairs)
                counts[split + "_evidence"] += int(bool(valid))
                counts[split + "_eligible"] += int(bool(sel[i]["selected"]))
                counts[split + "_visible_success"] += int(
                    any(x["q"] in sel[i]["eligible"] for x in slots)
                )
            splits.setdefault(split, set()).add(meta["cluster"])
            counts[split] += 1
            line(
                b,
                dict(
                    i=i,
                    id=sid,
                    split=split,
                    q=cur["q"],
                    cluster=meta["cluster"],
                    slots=slots,
                    valid=valid,
                    diagnosis=gold["diagnosis"],
                    order=order,
                    memory=[gold["memory"][j]["answer"] for j in order],
                ),
            )
    assert len(people) == 700 and not splits["hold"] & splits["fit"]
    summary = dict(
        counts=counts,
        max_tokens=lengths,
        source=sha(out / "public.jsonl"),
        labels=sha(out / "local_only.jsonl"),
        overlap_dev=len(splits["dev"] & splits["fit"]),
    )
    save(out / "verified.json", summary)
    print(summary)


if __name__ == "__main__":
    p = Path(sys.argv[1])
    p.mkdir()
    shutil.copy(__file__, p)
    try:
        run(p)
    except Exception:
        (p / "status").write_text("failed")
        (p / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
    (p / "status").write_text("complete")
