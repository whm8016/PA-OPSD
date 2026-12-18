"""No network. Assemble an offline evidence viewer from the verified replies."""

import sys
import json
from pathlib import Path
from .policy import PACK, NAMES, read, dump, sha, load
from .transfer import POOLS


def run(out):
    out.mkdir()
    root = out.parent
    assert load(root / "verify01/verified.json")["hash"] == sha(
        root / "external01/results.json"
    )
    public = read(PACK / "public.jsonl")
    data = {}
    for k in ["main", "six", "four"]:
        recs = read(root / "external01" / (k + ".jsonl"))
        for i, (r, p) in enumerate(zip(recs, public, strict=True)):
            assert r.pop("id") == p["id"]
            r["index"] = i + 1
            r["card"] = p["public"][1]["content"]
        data[k] = recs
    obj = dict(
        rows=data,
        names={"main": NAMES, **POOLS},
        result=load(root / "external01/results.json"),
    )
    template = Path(__file__).with_name("inspect.html").read_text("utf8")
    dest = out / "逐题核对.html"
    with dest.open("x", encoding="utf8") as f:
        f.write(
            template.replace(
                "/*PAYLOAD*/",
                json.dumps(obj, ensure_ascii=False).replace("<", r"\u003c"),
            )
        )
    dump(out / "summary.json", dict(sha=sha(dest), pools=3, n=140))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
