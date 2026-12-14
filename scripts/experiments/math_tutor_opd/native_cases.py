"""Build matched tutoring-chat prompts, optionally replacing only training reply targets."""

import argparse
import hashlib
import re
from pathlib import Path

import jinja2
import yaml
from transformers import AutoTokenizer

from .benchmark import group, read, use_tutorrl_template, write
from .prepare import valid_history
from .strong_teacher import MANIFEST_SHA, RELEASE_REVISION


def training_case(row, template, stop):
    raw = row["public"]
    history = raw.split("\n\n[Dialog History]\n", 1)[1].removesuffix(
        "\n\n[Next tutor response]\n"
    )
    if not valid_history(history):
        raise ValueError("invalid history for public tutoring chat")
    turns = re.split(r"(?m)^(Tutor|Teacher|Student):[ \t]*", history.strip())
    question = turns[2].strip()
    if group(question) != row["group"]:
        raise ValueError("question does not match the case identifier")
    messages = [
        {"user": "Student" if role == "Student" else "Teacher", "text": text.strip()}
        for role, text in zip(turns[3::2], turns[4::2], strict=True)
    ]
    dialog = "\n".join(m["user"] + ": " + m["text"] for m in messages)
    return {
        "group": row["group"],
        "task": "scaffolding_generation",
        "problem": question,
        "dialog_history": messages,
        "system_prompt": template.render(question=question, dialog_history=dialog),
        "stop": stop,
    }


def build(args):
    config_data = args.config.read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(config_data).hexdigest()
        != "fd08dc471b9d86c9e4ec2229b85e407d3dbf37415ecd2f5e07f5efed37c88078"
    ):
        raise ValueError("unexpected Scaffolding prompt")
    cfg = yaml.safe_load(config_data)
    template = jinja2.Template(cfg["system_prompt"])
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    template_sha = use_tutorrl_template(tok, args.template)

    def render(body):
        messages = [{"role": "user", "content": body}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        expected = tok.encode(text, add_special_tokens=False)
        if tok.encode(text, add_special_tokens=True) != expected:
            raise ValueError("training encoding differs from benchmark token IDs")
        return text

    source = {
        k: read(args.source / (k + ".json"))
        for k in ("warm", "update", "dev", "open_dev")
    }
    teaching_prompts = [
        training_case(r, template, cfg["stop"]) for r in source["update"]
    ]
    labels = None
    if args.teacher_run:
        gen = args.teacher_run
        bound = read(gen / "config.json")
        if (
            read(gen / "status.json")["state"] != "complete"
            or bound.get("release", {}).get("revision")
            != RELEASE_REVISION
            or bound.get("release_manifest_sha256") != MANIFEST_SHA
            or bound.get("tutorrl_template_sha256") != template_sha
            or bound["arms"] != ["tutorrl"]
        ):
            raise ValueError(
                "teacher targets require verified released TutorRL generation"
            )
        labels = read(gen / "tutorrl.json")
        for prompt, reply in zip(teaching_prompts, labels, strict=True):
            if any(reply[k] != v for k, v in prompt.items()):
                raise ValueError("teacher used a different sample or prompt")
    args.out.mkdir(parents=True, exist_ok=False)
    fallback = []
    for fold, rows in source.items():
        result = []
        for i, row in enumerate(rows):
            case = training_case(row, template, cfg["stop"])
            body = case["system_prompt"]
            public = render(body)
            new = dict(row, public=public, dpo_public=public)
            for name in ("privileged", "swapped"):
                notes = (
                    row[name]
                    .rsplit("\n\n[Student solution is correct]\n", 1)[1]
                    .removesuffix("\n\n[Next tutor response]\n")
                )
                new[name] = render(body + "\n\n[Student solution is correct]\n" + notes)
            if labels is not None and fold == "update":
                target = labels[i]["generated_teacher_utterance"].strip()
                if target:
                    new["chosen"] = target
                else:
                    fallback.append(row["group"])
            result.append(new)
        write(args.out / (fold + ".json"), result)
    write(args.out / "training_prompts.json", teaching_prompts)
    write(
        args.out / "manifest.json",
        {
            "source": str(args.source),
            "source_files": {
                k: hashlib.sha256(
                    (args.source / (k + ".json")).read_bytes()
                ).hexdigest()
                for k in source
            },
            "template_sha256": template_sha,
            "teacher_generation": str(args.teacher_run) if args.teacher_run else None,
            "teacher_responses_sha256": hashlib.sha256(
                (args.teacher_run / "tutorrl.json").read_bytes()
            ).hexdigest()
            if labels is not None
            else None,
            "fallback_to_author": fallback,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "tokenizer", "config", "template", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--teacher-run", type=Path)
    build(p.parse_args())
