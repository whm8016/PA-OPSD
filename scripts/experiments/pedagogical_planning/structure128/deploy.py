"""Pack clean upstream code, the adapter and public questions only."""

import sys, shutil, traceback
from pathlib import Path
from .build import (
    ROOT,
    ARCH,
    UP,
    PIN,
    load,
    save,
    rows,
    line,
    sha,
    official,
    Tokenizer,
    TOK,
    encoded,
)
from ..qwen_md import job


def pack(out, tag, count):
    e = official()
    assert count in (2, 140)
    if count == 140:
        assert load(ROOT / "smoke_read01/results.json")["n"] == 2
        assert load(ROOT / "learn_read01/review.json")["steps"] == 64
        assert tag == "learn01"
    src = ROOT / tag
    assert load(src / "returned.json")["exit"] == 0
    p = out / "payload"
    p.mkdir()
    for f in ["adapter_config.json", "adapter_model.safetensors"]:
        path = src / "result/adapter" / f
        assert sha(path) == load(src / "returned.json")["files"]["result/adapter/" + f]
        shutil.copy(path, p)
    for f in ["eval_ai_tutor.py", "openai_helper.py", "gpt_memory_diagnose.py"]:
        shutil.copy(UP / f, p)
    shutil.copy(PIN, p / "pin.json")
    shutil.copy(Path(__file__).with_name("serve.py"), p / "worker.py")
    g = {v["_key"]: v for v in rows(ARCH / "gold.jsonl")}
    ids = {}
    tok = Tokenizer.from_file(str(TOK))
    sizes = load(ROOT / "data02/sizes.json")
    shutil.copy(ARCH / "manifest.json", out / "baseline_manifest.json")
    save(
        p / "prompt_hashes.json",
        {
            k: load(ARCH / "manifest.json")["prompt_sha256"][k]
            for k in list(g)
            if k in sizes
        },
    )
    with (
        (p / "queries.jsonl").open("x", encoding="utf8") as a,
        (p / "inputs.jsonl").open("x", encoding="utf8") as b,
    ):
        for v in list(rows(ARCH / "inputs.jsonl"))[:count]:
            k = v["_key"]
            q = dict(_key=k, memory=[dict(query=x["query"]) for x in g[k]["memory"]])
            msg = e._build_prompts(v, q)
            assert msg == e._build_prompts(v, g[k]) and e._sample_key(v) == k
            assert sizes[k] == len(encoded(tok, *msg)) and len(v["history_info"]) == 199
            line(a, q)
            line(b, v)
            ids[k] = sizes[k]
    assert len(ids) == count
    save(
        p / "config.json",
        dict(ids=ids, source=tag, files={f.name: sha(f) for f in p.iterdir()}),
    )
    save(out / "samples.json", ids)
    return p


if __name__ == "__main__":
    tag, source, count, *extra = sys.argv[1:]
    out = ROOT / tag
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        p = pack(out, source, int(count))
        job.ROOT = ROOT
        if "local" not in extra:
            job.remote(out, p, "pilot" if count == "2" else "full")
        (out / "status").write_text("complete")
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
