"""Self-contained local paired reply reader, no model or network calls."""

from .analysis import cols, names, versus
from .panel import root, read, obj, here, sha
import sys, json, shutil


def build(out):
    payload = dict(
        rows=read(out / "paired.jsonl"),
        summary=obj(out / "summary.json"),
        cols=cols,
        names=names,
        versus=versus,
    )
    notes = dict(
        t.split("|", 1)
        for t in (here / "reading.psv").read_text("utf-8-sig").splitlines()
    )
    assert set(notes) == {str(r["row"]) for r in payload["rows"]}
    payload["notes"] = notes
    page = (
        (here / "template.html")
        .read_text("utf-8-sig")
        .replace(
            "__PAYLOAD__",
            json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c"),
        )
    )
    assert len(payload["rows"]) == 32 and all(
        len(x["views"]) == 5 for x in payload["rows"]
    )
    f = out / "教师回复对照.html"
    f.write_text(page, encoding="utf-8")
    for path in ["template.html", "viewer.py", "reading.psv"]:
        shutil.copy2(here / path, out / path)
    print(sha(f))


if __name__ == "__main__":
    build(root / sys.argv[1])
