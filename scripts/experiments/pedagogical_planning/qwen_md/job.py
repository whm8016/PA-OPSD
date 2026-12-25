import ctypes, os, sys, shutil, traceback, re, random, json
from pathlib import Path
from tokenizers import Tokenizer
from .prepare import rows, load, sha, save, PIN, TOK

HERE = Path(__file__).parent
ROOT = Path("outputs/pa_opsd/pedagogical_planning/qwen_md_20261219_r1")
UUID = "GPU-7d80f4ff-28eb-54ee-af65-995134cc03ba"


def gate_prompt(tok, ids):
    from .prepare import D, encoded

    text = tok.decode(ids, skip_special_tokens=False)
    pre = "<|im_start|>system\n" + D + "<|im_end|>\n<|im_start|>user\n"
    post = "<|im_end|>\n<|im_start|>assistant\n"
    assert text.startswith(pre) and text.endswith(post)
    user = text[len(pre) : -len(post)]
    assert encoded(tok, D, user) == ids
    system = (
        D.split("仅输出两行")[0]
        + "仅输出三行。第一行判断是否有可类比证据，只写有或无。第二行若有，依次写候选字母、关系（同构或变式）、该次作答结果（对或错），用空格分隔。若无，第二行只写跳过。第三行写英文诊断。"
    )
    return encoded(tok, system, user)


def target(tok, r, k, gate=False):
    if k == "memory":
        words = [json.dumps(a, ensure_ascii=False) for a in r["memory"]]
        text = "[" + ", ".join(words) + "]"
        start = 1
        spans = []
        for a in words:
            spans.append((start + 1, start + len(a) - 1))
            start += len(a) + 2
        fields = ["a1", "a2", "a3", "format"]
        weights = [0.3, 0.3, 0.3, 0.1]
    else:
        v = r["valid"][0] if r["valid"] else "无"
        text = v + "\n" + r["diagnosis"]
        spans = [(0, len(v)), (len(v) + 1, len(text))]
        fields = ["evidence", "diagnosis", "format"]
        weights = [0.38, 0.57, 0.05]
        if gate:
            tag = "有" if r["valid"] else "无"
            v = v if r["valid"] else "跳过"
            text = tag + "\n" + v + "\n" + r["diagnosis"]
            spans = [(0, 1), (2, len(v) + 2), (len(v) + 3, len(text))]
            fields = ["available", "evidence", "diagnosis", "format"]
            weights = [0.19, 0.19, 0.57, 0.05]
    e = tok.encode(text, add_special_tokens=False)
    labels = []
    for a, b in e.offsets:
        f = [i for i, (x, y) in enumerate(spans) if a < y and b > x]
        assert len(f) <= 1
        labels.append(f[0] if f else len(spans))
    labels.append(len(spans))
    if gate and k != "memory":
        assert labels.count(0) == 1 and labels[0] == 0
    assert tok.decode(e.ids) == text and set(labels) == set(range(len(fields)))
    return dict(
        fields=fields,
        tokens=e.ids + [151645],
        mask=labels,
        weights=dict(zip(fields, weights)),
    )


def pack(out, mode, arm, probe=False, gate=False):
    d = ROOT / "data04"
    m = load(d / "verified.json")
    assert (
        sha(d / "public.jsonl") == m["source"]
        and sha(d / "local_only.jsonl") == m["labels"]
    )
    tok = Tokenizer.from_file(str(TOK))
    a = list(rows(d / "public.jsonl"))
    b = list(rows(d / "local_only.jsonl"))
    assert all(i == x["i"] == y["i"] for i, (x, y) in enumerate(zip(a, b, strict=True)))
    fit = [x["i"] for x in b if x["split"] == "fit"]
    rng = random.Random(42)
    rng.shuffle(fit)
    hold = [x["i"] for x in b if x["split"] == "hold"]
    dev = [x["i"] for x in b if x["split"] == "dev"]
    rng.shuffle(hold)
    rng.shuffle(dev)
    if mode == "short":
        longest = max(fit, key=lambda i: len(a[i]["prompts"]["memory"]))
        other = next(
            i
            for i in fit
            if i != longest
            and b[i]["valid"]
            and b[i]["diagnosis"] == "Transfer Deficit"
        )
        if gate:
            longest = max(
                (i for i in fit if not b[i]["valid"]),
                key=lambda i: len(a[i]["prompts"]["memory"]),
            )
        fit = [other, longest]
        evaluation = [10, 205]
    elif mode == "pilot":
        fit = fit[:64]
        evaluation = hold[:16] + dev[:16]
    elif mode == "full":
        evaluation = hold + dev
    else:
        raise ValueError(mode)
    assert arm in ("state", "raw") and not set(fit) & set(evaluation)
    assert not {b[i]["cluster"] for i in fit} & {b[i]["cluster"] for i in hold}
    train = []
    test = []
    if gate:
        for i in fit + evaluation:
            for k in ("raw", "state"):
                a[i]["prompts"][k] = gate_prompt(tok, a[i]["prompts"][k])
    for i in fit:
        for task in [arm, "memory"]:
            train.append(
                dict(
                    i=i,
                    task=task,
                    prompt=a[i]["prompts"][task],
                    **target(tok, b[i], task, gate),
                )
            )
    for i in evaluation:
        for task in ["raw", "state", "memory"]:
            test.append(dict(i=i, task=task, prompt=a[i]["prompts"][task]))
    p = out / "payload"
    p.mkdir()
    save(out / "samples.json", dict(train=fit, test=evaluation, manifest=m))
    save(p / "train.json", train)
    save(p / "test.json", test)
    shutil.copy(PIN, p / "pin.json")
    shutil.copy(HERE / "worker.py", p)
    compile((p / "worker.py").read_text("utf8"), "worker.py", "exec")
    save(
        p / "config.json",
        dict(
            **({"gate": True} if gate else {}),
            arm=arm,
            mode=mode,
            seed=42,
            lr=1e-4,
            short=mode == "short",
            before=mode == "short" or probe,
            accum=4 if mode != "full" else 2,
            files={f.name: sha(f) for f in p.iterdir()},
        ),
    )
    return p


def remote(out, p, mode, *, port="21647", uuid=UUID, per_card=False):
    assert (
        os.name == "nt"
        and not ctypes.windll.kernel32.GetConsoleWindow()
        and re.fullmatch("[a-z0-9_]+", out.name)
    )
    assert port in {"21592","21647"} and re.fullmatch(r"GPU-[0-9a-f-]{36}",uuid)
    os.environ["TUTOR_CLAIMS_PORT"] = port
    from ...study_cards.math_teacher import ship
    from ...study_cards.math_teacher import access
    from ...skill_evolution import transfer

    assert access.PORT==port
    assert "CREATE_NO_WINDOW" in Path(transfer.__file__).read_text("utf8")
    assert ship.host.endswith("@gpu.example.invalid")
    ship.WHERE = "opsd-bupt/runs/" + ROOT.name
    ship.identity = lambda: (
        'set -eu; umask 077; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '
        + uuid
        + "; "
    )
    status = ship.ssh(
        ship.identity()
        + """nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|nohup|queue|watch|sleep|flock/ {print $1,$2}'
flock -n "$HOME/opsd-bupt/experiment-gpu.lock" true || echo locked
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218.lock" true || echo locked
mkdir -p """
        + ship.WHERE
    )
    save(out / "queue.json", dict(status=status, uuid=uuid, port=port))
    if not per_card:
        assert not status.strip(), status
    dest = ship.host + ":" + ship.WHERE + "/probe_" + out.name + ".json"
    ship.scp(p / "config.json", dest)
    ship.scp(dest, out / "echo.json")
    assert sha(out / "echo.json") == sha(p / "config.json")
    save(
        out / "transport.json",
        dict(console=0, flags=transfer.sp.CREATE_NO_WINDOW, roundtrip=True),
    )
    limit = {"short": 900, "pilot": 3600, "full": 13500}[mode]
    cmd = (
        'flock -n -E 96 "$HOME/opsd-bupt/experiment-gpu.lock" '
        + ship.PY
        + " -B -u worker.py "
        + ship.MODEL
    )
    place = ship.launch(out, p, cmd, limit, **({"wait_card":uuid} if per_card else {}))
    ship.collect(out, place, limit + (14600 if per_card else 0))


def main():
    tag, mode, arm = sys.argv[1:4]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        p = pack(out, mode, arm, "probe" in sys.argv[4:], "gate" in sys.argv[4:])
        if "local" not in sys.argv[4:]:
            remote(out, p, mode)
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
    (out / "status").write_text("complete")


if __name__ == "__main__":
    main()
