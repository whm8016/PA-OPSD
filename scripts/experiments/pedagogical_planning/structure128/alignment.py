"""Verify every final target against the released human record and replay its public state."""

import sys, shutil, traceback, json
from collections import Counter
from datetime import datetime
from .build import (
    load,
    save,
    rows,
    ROOT,
    official,
    TOK,
    Tokenizer,
    G,
    encoded,
    LAST,
)
from ..qwen_md.prepare import PRIOR, STATE, evidence


def check(out):
    e = official()
    data = ROOT / "data02"
    ids = load(data / "panel.json")["fit"]
    pub = {
        v["id"]: v["hist"]
        for v in rows(PRIOR / "data01/public.jsonl")
        if v["id"] in ids
    }
    states = {
        v["sample_id"]: v for v in rows(STATE / "states.jsonl") if v["sample_id"] in ids
    }
    orig = {
        e._sample_key(v): v
        for v in rows(G / "gold_inputs.jsonl")
        if str(v["uid"]) in {k.split("||")[0] for k in ids}
    }
    gold = {
        v["_key"]: v
        for v in rows(G / "upstream/data/XES3G5M/human_an_updated.jsonl")
        if v["_key"] in ids
    }
    tok = Tokenizer.from_file(str(TOK))
    meta = list(rows(LAST / "local_only.jsonl"))
    c = Counter()
    trace = []
    for k, x, y in zip(
        ids, load(data / "students.json"), load(data / "train.json"), strict=True
    ):
        assert meta[x["i"]]["id"] == k and x["i"] == y["i"]
        g = gold[k]
        v = orig[k]
        h = pub[k]
        s = states[k]
        assert len(h) == 200 and len(v["history_info"]) == 199
        for text, m in zip([*v["history_info"], v["question_info"]], h, strict=True):
            assert (
                text.startswith("[" + m["q"] + "]")
                and m["time"] in text
                and text.rstrip().endswith("正确" if m["ok"] else "错误")
            )
        a, slots = evidence(h, s)
        assert slots == meta[x["i"]]["slots"] and all(
            datetime.fromisoformat(r["time"]) < datetime.fromisoformat(h[-1]["time"])
            for r in slots
        )
        assert tok.decode(x["prompt"], skip_special_tokens=False).endswith(
            "<|im_start|>user\n" + a["state"] + "<|im_end|>\n<|im_start|>assistant\n"
        )
        assert tok.decode(x["tokens"]) == g["diagnosis"]
        fake = dict(
            diagnosis="SENTINEL",
            reason="SENTINEL",
            content="SENTINEL",
            memory=[dict(query=u["query"], answer="SENTINEL") for u in g["memory"]],
        )
        assert encoded(tok, *e._build_prompts(v, fake)) == y["prompt"]
        z = json.loads(tok.decode(y["tokens"]))
        assert not e._validate_output(z, [u["query"] for u in g["memory"]])
        assert [v["answer"] for v in z["memory"]] == [v["answer"] for v in g["memory"]]
        assert all(g[f] == z[f] for f in ["diagnosis", "reason", "strategy", "content"])
        for j, k2 in enumerate(y["fields"][:-1]):
            text = tok.decode([t for t, m in zip(y["tokens"], y["mask"]) if m == j])
            word = z["memory"][j]["answer"] if j < 3 else g[k2]
            assert json.dumps(word, ensure_ascii=False)[1:-1] in text
        c.update(
            dict(
                students=1,
                events=199,
                strict=s["prefix_size"],
                excluded=199 - s["prefix_size"],
                slots=len(slots),
            )
        )
        trace.append(
            dict(
                i=x["i"],
                size=len(y["prompt"]),
                targets=len(y["tokens"]),
                before=s["prefix_size"],
                slots=len(slots),
                diagnosis=g["diagnosis"],
            )
        )
    save(out / "trace.json", trace)
    save(out / "summary.json", c)
    print(c)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        check(out)
    except Exception:
        (out / "failed.txt").write_text(traceback.format_exc(), "utf8")
        raise
