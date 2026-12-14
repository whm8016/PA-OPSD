"""Frozen tutor response generation on paired, public development prefixes."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def public_records(name, needed):
    if name == "mathdial":
        for r in lines(Path("outputs/mathdial_opd/prep_20261211_r2/dev.jsonl")):
            if r["id"] in needed:
                yield (
                    r["id"],
                    f"Problem: {r['question']}\nInitial student work: {r['mistake']}\n{r['history']}",
                    r["history"].rsplit("Student: ", 1)[1],
                    r["reply"],
                )
    elif name == "bridge":
        path = Path("data/bridge/repo/dataset/validation.json")
        for i, r in enumerate(json.loads(path.read_text(encoding="utf8"))):
            key = f"validation/{i}/{r['c_id']}"
            if key in needed:
                history = "\n".join(f"{t['user']}: {t['text']}" for t in r["c_h"])
                yield (
                    key,
                    f"Topic: {r['lesson_topic']}\n{history}",
                    r["c_h"][-1]["text"],
                    " ".join(t["text"] for t in r["c_r_"]),
                )
    else:
        for r in lines(Path("data/socrateach/single/SocraTeach_single.jsonl")):
            if r["id"] in needed:
                head, first = r["history"][0]
                question = (
                    head.rsplit("[Problem]", 1)[1].split("[Answer]", 1)[0].strip()
                )
                history = [f"Problem: {question}", f"Tutor: {first}"]
                for student, tutor in r["history"][1:]:
                    history.extend([f"Student: {student}", f"Tutor: {tutor}"])
                history.append("Student: " + r["prompt"])
                yield r["id"], "\n".join(history), r["prompt"], r["response"]


def prepare(out, n):

    rows = []
    for name in ("mathdial", "bridge", "socrateach"):
        pairs = list(
            lines(Path(f"outputs/tutoring_screen/pairs_{name}_20261211_r3/pairs.jsonl"))
        )
        needed = {p[k] for p in pairs for k in ["id", "alternative"]}
        records = {
            k: (ctx, last, reply)
            for k, ctx, last, reply in public_records(name, needed)
        }
        pairs.sort(key=lambda p: digest("20261212/" + p["id"]))
        groups = set()
        selected = []
        for pair in pairs:
            key = pair["id"]
            context, last, reference = records[key]
            group = pair["qid"]
            if group in groups or not last.strip():
                continue
            groups.add(group)
            selected.append(
                {
                    "dataset": name,
                    "id": key,
                    "group": group,
                    "context": context,
                    "latest": last,
                    "reference": reference,
                    "alternative": records[pair["alternative"]][2],
                    "alternative_id": pair["alternative"],
                }
            )
            if len(selected) == n:
                break
        if len(selected) != n or n < 2:
            raise ValueError(
                "need at least two distinct groups per dataset and enough pairs"
            )
        for i, row in enumerate(selected):
            row["donor"] = selected[(i + 1) % n]["id"]
        rows.extend(selected)
    save(out / "cases.json", rows)


def lcs_f1(a, b):
    a, b = [re.findall(r"\w+|[^\w\s]", s.lower()) for s in (a, b)]
    prev = [0] * (len(b) + 1)
    for token in a:
        cur = [0]
        for j, target in enumerate(b):
            cur.append(prev[j] + 1 if token == target else max(cur[-1], prev[j + 1]))
        prev = cur
    return 2 * prev[-1] / max(1, len(a) + len(b))


def backend(args):
    if args.server:
        import requests

        def call(messages, limit):
            resp = requests.post(
                args.server.rstrip("/") + "/v1/chat/completions",
                json={
                    "model": args.model,
                    "messages": messages,
                    "temperature": 0,
                    "seed": 20261212,
                    "max_tokens": limit,
                },
                timeout=180,
            )
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            content = choice["message"]["content"]
            return ("" if content is None else content.strip()), choice["finish_reason"]

        return call
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    net = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.float32 if args.device == "cpu" else torch.bfloat16,
        )
        .to(args.device)
        .eval()
    )

    @torch.inference_mode()
    def call(messages, limit):
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        ids = tok(text, add_special_tokens=False, return_tensors="pt").to(args.device)
        if ids.input_ids.size(1) + limit > net.config.max_position_embeddings:
            raise ValueError("context too long")
        seq = net.generate(**ids, do_sample=False, max_new_tokens=limit)
        tail = seq[0, ids.input_ids.size(1) :]
        return tok.decode(tail, skip_special_tokens=True).strip(), "eos" if tail[
            -1
        ].item() in tok.all_special_ids else "length"

    return call


def experiment(args):
    rows = json.loads(args.cases.read_text(encoding="utf8"))
    save(
        args.out / "config.json",
        {
            "model": args.model,
            "device": args.device,
            "server": args.server,
            "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            "seed": 20261212,
            "temperature": 0,
            "diagnosis_tokens": 40,
            "reply_tokens": 80,
            "updates": 0,
        },
    )
    generate = backend(args)
    notes = {}
    totals = {}
    blind = []
    blind_key = []
    with (args.out / "calls.jsonl").open("x", encoding="utf8") as log:

        def call(row, task, prompt, limit):
            msgs = [
                {"role": "system", "content": "You are a math tutor."},
                {"role": "user", "content": prompt},
            ]
            text, stop = generate(msgs, limit)
            print(
                json.dumps(
                    {
                        "dataset": row["dataset"],
                        "id": row["id"],
                        "task": task,
                        "messages": msgs,
                        "text": text,
                        "stop": stop,
                    }
                ),
                file=log,
                flush=True,
            )
            return text

        for row in rows:
            notes[row["dataset"], row["id"]] = call(
                row,
                "diagnose",
                row["context"]
                + "\nIn one sentence, identify what the learner needs now. Ground your judgment in the latest student turn.",
                40,
            )
        for row in rows:
            name = row["dataset"]
            replies = {}
            for arm in ("direct", "matched", "swapped"):
                prompt = row["context"]
                if arm != "direct":
                    key = row["id"] if arm == "matched" else row["donor"]
                    prompt += "\nTentative assessment: " + notes[name, key]
                reply = call(
                    row,
                    arm,
                    prompt + "\nWrite only the tutor's next reply to this learner.",
                    80,
                )
                replies[arm] = reply
                ref = lcs_f1(reply, row["reference"])
                neg = lcs_f1(reply, row["alternative"])
                record = totals.setdefault(name, {}).setdefault(
                    arm, {"n": 0, "wins": 0, "ties": 0, "empty": 0, "ref_f1_sum": 0.0}
                )
                record["n"] += 1
                record["empty"] += int(not reply)
                record["wins"] += int(ref > neg)
                record["ties"] += int(ref == neg and bool(reply))
                record["ref_f1_sum"] += ref
            order = list(replies)
            random.Random(digest(name + row["id"])).shuffle(order)
            case_id = digest(name + "/" + row["id"])[:16]
            blind_key.append(
                {"case_id": case_id, "dataset": name, "id": row["id"], "order": order}
            )
            blind.append(
                {
                    "case_id": case_id,
                    "public_context": row["context"],
                    "replies": [replies[k] for k in order],
                }
            )
    save(args.out / "blind.json", blind)
    save(args.out / "blind_key.json", blind_key)
    save(args.out / "scores.json", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-dataset", type=int, default=4)
    parser.add_argument("--model")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--server")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.stage == "run" and (not args.model or not args.cases):
        parser.error("run requires --model and --cases")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "status.json", {"state": "running"})
    try:
        prepare(args.out, args.per_dataset) if args.stage == "prepare" else experiment(
            args
        )
    except BaseException as exc:
        save(args.out / "status.json", {"state": "failed", "error": str(exc)})
        raise
    save(args.out / "status.json", {"state": "complete"})
