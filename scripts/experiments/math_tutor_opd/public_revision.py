"""Evaluate and revise tutor replies using a local OpenAI-compatible model and public history."""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

SYSTEM = "You are an experienced math tutor. Help the student think through the problem without giving away the final answer. Respond in at most two sentences."
REVIEW = {
    "generic": "Review the draft tutor feedback for its overall quality, usefulness and clarity. Write a private review to help improve it. Consider what the student should do next.",
    "step": "Independently recompute the student's reasoning in order. Name the first incorrect operation or assumption and verify it explicitly. If all the reasoning is sound, record that instead. Check if the draft addresses your finding.",
}
FINAL = "Use the private review to write the next tutor reply to the student. Return only the student-facing feedback, in at most two sentences."
JUDGE = "Which tutor response more accurately points out the specific location of the student's actual mathematical mistake? Read the full conversation. Prefer a specific, correct diagnosis to generic encouragement. Return only A or B."


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conversation(turns):
    return "\n".join(f"{turn['user']}: {turn['text']}" for turn in turns)


def tutor_prefix(case):
    return (
        "Problem: "
        + case["problem"]
        + "\nConversation:\n"
        + conversation(case["dialog_history"])
    )


def request(server, model, system, prompt, limit):
    if urlparse(server).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("this experiment requires a loopback model")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "seed": 20261212,
        "max_tokens": limit,
    }
    for attempt in range(2):
        try:
            result = requests.post(
                f"{server}/v1/chat/completions", json=payload, timeout=180
            )
            result.raise_for_status()
            response = result.json()
            if response["model"] != model:
                raise ValueError("unexpected serving model")
            choice = response["choices"][0]
            return {
                "text": (choice["message"]["content"] or "").strip(),
                "reason": choice["finish_reason"],
                "usage": response["usage"],
                "messages": messages,
                "attempts": attempt + 1,
            }
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
            time.sleep(1)


def public_replies(case, ask):
    public = tutor_prefix(case)
    draft = ask(SYSTEM, public + "\nWrite the next tutor response.", 72)
    items = {"direct": draft}
    base = public + "\nDraft tutor feedback: " + draft["text"]
    for mode, instruction in REVIEW.items():
        note = ask(
            "You are reviewing a math tutor's draft. Write private notes in at most 80 tokens.",
            base + "\n" + instruction,
            96,
        )
        items[mode + "_note"] = note
        items[mode] = ask(
            SYSTEM, base + "\nPrivate review: " + note["text"] + "\n" + FINAL, 72
        )
    return {"group": case["group"], "responses": items}


def judge_pair(case, ask):
    records = []
    for order in (("yes", "no"), ("no", "yes")):
        prompt = (
            conversation(case["dialog_history"])
            + "\n\nA. "
            + case[order[0]]
            + "\nB. "
            + case[order[1]]
        )
        record = ask(JUDGE, prompt, 5)
        match = re.fullmatch(r"\s*([AB])[.!]?\s*", record["text"], re.IGNORECASE)
        pick = match[1].upper() if match else ""
        right = "AB"[order.index("yes")]
        records.append(
            dict(**record, picked=pick, correct_letter=right, correct=pick == right)
        )
    return {"id": case["id"], "responses": records}


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "model": args.model,
        "mode": args.mode,
        "cases_sha256": digest(args.cases),
        "source_sha256": digest(Path(__file__)),
        "runtime_manifest_sha256": digest(args.runtime),
    }
    config = out / "config.json"
    if config.exists() and read(config) != identity:
        raise ValueError("refusing to resume a different experiment")
    save(config, identity)
    cases = read(args.cases)
    if args.mode == "revision":
        # The producer sees only these fields. Shuffle across the correctness/source strata.
        cases = [
            {k: c[k] for k in ("group", "problem", "dialog_history")} for c in cases
        ]
        random.Random(20261212).shuffle(cases)
    key = "group" if args.mode == "revision" else "id"
    if len({c[key] for c in cases}) != len(cases):
        raise ValueError("duplicate cases")
    rows_path = out / "rows.json"
    rows = read(rows_path) if rows_path.exists() else []
    if [r[key] for r in rows] != [c[key] for c in cases[: len(rows)]]:
        raise ValueError("saved rows do not match cases")

    def ask(system, prompt, limit):
        return request(args.server, args.model, system, prompt, limit)

    save(out / "status.json", {"state": "running", "done": len(rows), "n": len(cases)})
    try:
        for c in cases[len(rows) :]:
            row = (
                public_replies(c, ask)
                if args.mode == "revision"
                else judge_pair(c, ask)
            )
            rows.append(row)
            save(rows_path, rows)
            save(
                out / "status.json",
                {"state": "running", "done": len(rows), "n": len(cases)},
            )
        save(
            out / "status.json",
            {
                "state": "complete",
                "n": len(rows),
                "external_calls": 0,
                "optimizer_steps": 0,
            },
        )
    except BaseException as exc:
        save(
            out / "status.json",
            {"state": "failed", "error": repr(exc), "done": len(rows), "n": len(cases)},
        )
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("judge", "revision"))
    for key in ("cases", "out", "runtime"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True)
    run(p.parse_args())
