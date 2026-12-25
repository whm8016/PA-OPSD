"""One fixed final deployment. Upstream owns all grading logic. Single, no-retry transport."""

import ctypes, sys, time, subprocess, hashlib, json, shutil, threading, contextlib, io
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
from .build import ROOT, ARCH, DK, REV, save, load, sha, official
from .score import unique
from ...longtutor_reeval.judge_provider import PROVIDERS
from ...opd_evolution_research.adaptive.review import campus_connection


def digest(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()


def run(out, send):
    import httpx, openai

    official()
    import compute_ai_tutor_eval_metrics as m
    import openai_helper

    g = PROVIDERS["bupt"]
    assert (
        g.url == "https://myai.bupt.edu.cn/llm-gw/v1" and g.model == "deepseek-v4-flash"
    )
    source = ROOT / "official01"
    pred = source / "result/pred.jsonl"
    assert load(source / "returned.json")["files"]["result/pred.jsonl"] == sha(pred)
    assert load(source / "payload/config.json")["source"] == "learn01"
    assert sha(source / "payload/adapter_model.safetensors") == sha(
        ROOT / "learn01/result/adapter/adapter_model.safetensors"
    )
    assert load(ROOT / "read01/results.json")["model"]["n"] == 140
    gold = ARCH / "gold.jsonl"
    base = load(DK / "settings.json")
    assert (
        base["base_url"] == g.url
        and base["model"] == g.model
        and base["gold"] == sha(gold)
    )
    assert sha(Path(m.__file__)) == base["scorer"]
    ref = unique(gold)
    model = unique(pred)
    assert set(ref) == set(model) and len(model) == 140
    cfg = m.GradeConfig(g.model, 0, 2500, 1, False)
    plan = []
    local = threading.local()
    original = m._process_one_sample

    def trace(**kw):
        local.key = kw["key"]
        local.n = 0
        return original(**kw)

    def info(kw):
        assert (
            kw["model"] == g.model
            and kw["temperature"] == 0
            and kw["max_completion_tokens"] == 2500
        )
        local.n += 1
        assert local.n <= 5
        title = kw["messages"][1]["content"].splitlines()[0]
        return dict(
            key=local.key,
            slot=local.n,
            task=title if title.startswith("TASK:") else "content",
            hash=digest(kw["messages"]),
        )

    def mock(**kw):
        plan.append(info(kw))
        return NS(choices=[NS(message=NS(content="{}"))])

    def bind(f):
        openai_helper._get_openai_client = lambda *_: NS(
            chat=NS(completions=NS(create=f))
        )

    bind(mock)
    slots = {}
    for k, v in model.items():
        trace(key=k, pred=v, gold=ref[k], grade_cfg=cfg)
        pm = m._extract_memory_items(v)
        gm = m._extract_memory_items(ref[k])
        need = sum(
            bool(a["answer"].strip()) and not m._exact_match_memory(b, a)
            for a, b in zip(pm[:3], gm[:3])
        )
        need += int(
            bool(m._norm_text(v["diagnosis"]))
            and m._norm_text(v["diagnosis"]) != m._norm_text(ref[k]["diagnosis"])
        )
        need += int(bool(m._norm_text(v["content"])))
        assert need == local.n
        slots[k] = need
    assert (
        0 < len(plan) <= 700 and len(slots) == 140 and sum(slots.values()) == len(plan)
    )
    receipt = dict(
        authorization="2026-12-20 行吧",
        cap=700,
        model=g.model,
        endpoint=g.url,
        revision=REV,
        pred=sha(pred),
        gold=sha(gold),
        code=sha(Path(__file__)),
        requests=plan,
        counts=slots,
    )
    save(out / "plan.json", receipt)
    print("planned", len(plan), flush=True)
    if not send:
        return
    assert (
        receipt == load(ROOT / "plan01/plan.json")
        and out == ROOT / "judge01"
        and __debug__
        and not ctypes.windll.kernel32.GetConsoleWindow()
    )
    assert not (ROOT / "attempts").exists()
    ledger = ROOT / "attempts"
    ledger.mkdir()
    index = {(v["key"], v["slot"]): j for j, v in enumerate(plan)}
    lock = threading.Lock()
    next_at = 0.0
    stop = False
    done = set()

    def create(**kw):
        nonlocal next_at, stop
        item = info(kw)
        j = index[item["key"], item["slot"]]
        assert item == plan[j] and j < 700
        path = ledger / f"{j:03}"
        with lock:
            time.sleep(max(0, next_at - time.monotonic()))
            if stop or j in done:
                raise ValueError("stopped")
            with path.with_suffix(".claim").open("x") as f:
                json.dump(dict(**item, time=time.time()), f)
            done.add(j)
            next_at = time.monotonic() + 2
        try:
            kw["max_tokens"] = kw.pop("max_completion_tokens")
            res = client.chat.completions.create(
                **kw, extra_body={"thinking": {"type": "disabled"}}
            )
            save(path.with_suffix(".json"), res.model_dump(mode="json"))
            if res.model != g.model:
                stop = True
                raise ValueError("model")
            return res
        except Exception as ex:
            status = getattr(ex, "status_code", None)
            if status in (401, 403):
                stop = True
            if status == 429:
                with lock:
                    next_at = max(next_at, time.monotonic() + 60)
            save(
                path.with_suffix(".failed"),
                dict(error=type(ex).__name__, status=status),
            )
            raise RuntimeError("request failed") from None

    with (
        campus_connection(),
        httpx.Client(trust_env=False, follow_redirects=False, timeout=90) as http,
    ):
        assert http.head("https://myai.bupt.edu.cn/", timeout=12).status_code == 200
        proc = subprocess.run
        with patch(
            "subprocess.run",
            lambda *a, **kw: proc(*a, **kw, creationflags=subprocess.CREATE_NO_WINDOW),
        ):
            key = g.key()
        client = openai.OpenAI(
            api_key=key, base_url=g.url, max_retries=0, timeout=90, http_client=http
        )
        bind(create)
        m._process_one_sample = trace
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert (
                m.main(
                    [
                        "--pred",
                        str(pred),
                        "--gold",
                        str(gold),
                        "--out",
                        str(out / "official.metrics.jsonl"),
                        "--model",
                        g.model,
                        "--max_retries",
                        "1",
                        "--workers",
                        "3",
                        "--temperature",
                        "0",
                        "--limit",
                        "140",
                    ]
                )
                == 0
            )
        t = buf.getvalue()
        (out / "official.log").write_text(t, "utf8")
        summary = json.loads(t[t.index('{\n  "pred"') :])
        save(out / "summary.json", summary)
        assert (
            len(done) == len(plan)
            and summary["new"] == summary["samples"] == 140
            and summary["missing_gold"] == 0
        )
        print(summary["diagnosis"], summary["memory"], len(done))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["plan01", "plan"], ["judge01", "send"])
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        run(out, sys.argv[2] == "send")
    except Exception as ex:
        (out / "failed.txt").write_text(type(ex).__name__)
        raise
