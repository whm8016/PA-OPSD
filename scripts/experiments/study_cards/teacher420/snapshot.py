"""Read-only transfer of a completed 9-position smoke batch for examination, no scores."""

import sys, ctypes, json
from .panel import root, obj, read, sha, dump, line, tokenizer
from ...skill_evolution.transfer import call, opts

tag, job = sys.argv[1:]
assert not ctypes.windll.kernel32.GetConsoleWindow() and job == "gpu02"
a = obj(root / "access01.json")
d = root / tag
d.mkdir()
remote = obj(root / job / "launched.json")["remote"]
assert remote == "opsd-bupt/runs/" + root.name + "/" + job
txt = call(
    "ssh",
    *opts,
    "-o",
    "HostKeyAlias=[gpu.example.invalid]:21592",
    "-p",
    str(a["port"]),
    a["host"],
    'set -eu; test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = '
    + a["uuid"]
    + "; cd "
    + remote
    + "/result; test -f smoke.json; head -9 responses.jsonl",
)
v = [json.loads(s) for s in txt.splitlines()]
assert len(v) == 9 and set(t["i"] for t in v) == {45, 154}
tasks = {(t["i"], t["arm"]): t for t in read(root / "plan02/tasks.jsonl")}
for x in v:
    assert (
        x["prompt"] == tasks[x["i"], x["arm"]]["prompt"]
        and tokenizer().decode(x["tokens"], skip_special_tokens=True) == x["content"]
    )
    line(d / "short.jsonl", x)
    print(x["i"], x["arm"], x["content"])
dump(d / "checked.json", dict(n=len(v), api=0, sha=sha(d / "short.jsonl")))
