"""Exploratory reordering only. Operates on public rows without scores, references or solutions."""

import json
import sys
import tarfile
from pathlib import Path


def shared_first(old, new):
    """Promote one record while retaining the stable order of all other attempts."""
    shared = [s for s in old if s in new]
    for pool in (shared, new):
        for s in pool:
            if s.endswith("结果: 正确"):
                i = new.index(s)
                return [s] + new[:i] + new[i + 1 :]
    if shared:
        i = new.index(shared[0])
        return [new[i]] + new[:i] + new[i + 1 :]
    return list(new)


def change(a, b):
    key = "可引用历史"

    def pieces(row):
        head, body = row["public"][1]["content"].split("\n学情记录\n")
        text, tail = body.split("\n预测诊断：")
        return head, json.loads(text), tail

    h, x, t = pieces(a)
    h2, y, t2 = pieces(b)
    assert (h, t) == (h2, t2) and {**x, key: []} == {**y, key: []}
    y[key] = shared_first(x[key], y[key])
    content = (
        h + "\n学情记录\n" + json.dumps(y, ensure_ascii=False) + "\n预测诊断：" + t
    )
    return [b["public"][0], {"role": "user", "content": content}]


def build(root):
    from .cross_queue import load, read, sha

    rows = read(root / "panel.jsonl")
    assert (
        len(rows) == 700
        and sha(root / "panel.jsonl") == load(root / "config.json")["panel"]
    )
    jobs = []
    for i in range(140):
        a, b, c, d, r = rows[5 * i : 5 * i + 5]
        assert all(j["i"] == i and j["id"] == a["id"] for j in [a, b, c, d, r])
        public = change(a, b)
        source = next((j["source"] for j in (a, b, r) if j["public"] == public), "E")
        jobs.append(dict(b, public=public, source=source, arm="E"))
    with (root / "extra.jsonl").open("x", encoding="utf8") as f:
        for r in jobs:
            print(json.dumps(r, ensure_ascii=False), file=f)
    files = [
        root / "extra.jsonl",
        root / "追加顺序预案.md",
        Path(__file__),
        Path(__file__).with_name("write_extra.py"),
    ]
    meta = {
        "n": sum(x["source"] == "E" for x in jobs),
        "sha": {x.name: sha(x) for x in files},
        "prior": sha(root / "job.tgz"),
    }
    (root / "extra_config.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), "utf8"
    )
    with tarfile.open(root / "extra.tgz", "x:gz") as f:
        for p in [*files, root / "extra_config.json"]:
            f.add(p, arcname=p.name)
    print(meta["n"], sha(root / "extra.tgz"))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
