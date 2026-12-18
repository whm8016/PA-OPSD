"""Build the self-contained, local-only audit view."""

from pathlib import Path
import json, sys


def run(out):
    out.mkdir()
    root = out.parent

    def rows(f):
        return list(map(json.loads, (root / f).read_text("utf8").splitlines()))

    def get(f):
        return json.loads((root / f).read_text("utf8"))

    records = rows("review01/graded.jsonl")
    old = rows("review01/old.jsonl")
    train = [
        t
        for t in rows("raw02/train.jsonl")
        if any(k["key"] in ("19*49", "122/10") for k in t["marks"])
    ]
    data = dict(
        records=records,
        old=old,
        train=train,
        codes=get("review01/summary.json")["codes"],
        questions=get("raw02/questions.json"),
    )
    template = Path(__file__).with_name("inspect.html").read_text("utf8")
    html = template.replace(
        "/*ARCHIVE*/", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    )
    (out / "逐稿核对.html").write_text(html, "utf8")
    print(len(records), len(old), len(train))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
