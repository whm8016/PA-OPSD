"""Compare first-batch evidence from independent processes, without a GPU update."""

import json
import sys

from . import DEVICES, R, dump, hidden, lines, read, rows, sha


def compare(pilot, r, s):
    assert len(r) == 4
    ref = rows(pilot / "rollouts.jsonl")
    assert ref == r, "different tokens, CE, KL, or direct logit gradients"
    one = rows(pilot / "steps.jsonl")[0]
    assert one.keys() == s.keys()
    changes = {}
    for k in s:
        if k in ("grad", "logit_delta"):
            assert one[k] > 0 and s[k] > 0
            changes[k] = dict(
                short=one[k], full=s[k], relative=abs(s[k] - one[k]) / one[k]
            )
        else:
            assert one[k] == s[k], k
    return dict(
        first_batch_exact=True, step_bitwise_equal=one == s, measurements=changes
    )


def probe(tag, arm, folder):
    from ..skill_evolution.transfer import call, host, opts

    hidden()
    d = R / tag
    dest = read(d / "launched.json")["remote"]
    assert dest == "opsd-bupt/runs/adaptive_" + R.name + "/" + tag and tag in [
        "a01",
        "b01",
        "a02",
        "b02",
    ]
    cfg = read(d / "payload/bind.json")
    assert cfg["arm"] == arm
    det = cfg.get("deterministic", False)
    out = d / folder
    out.mkdir()
    cmd = f'''set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{DEVICES[21592]}"
cd {dest}/result
test "$(wc -l < steps.jsonl)" -ge 1
head -n 4 rollouts.jsonl
head -n 1 steps.jsonl'''
    if det:
        cmd += "\ncat step1.json"
    parts = [
        json.loads(l) for l in call("ssh", *opts, "-p", "21592", host, cmd).splitlines()
    ]
    assert len(parts) == 5 + int(det)
    lines(out / "first.jsonl", parts)
    short = (
        R
        / read(R / ("det_pair.json" if det else "smoke_pair.json"))["tags"][arm]
        / "result"
    )
    result = compare(short, parts[:4], parts[4])
    if det:
        assert result["step_bitwise_equal"] and parts[5] == read(short / "step1.json")
        result["step1"] = parts[5]
    dump(
        out / "comparison.json", dict(result, source=dest, sha=sha(out / "first.jsonl"))
    )
    print(result)


if __name__ == "__main__":
    probe(*sys.argv[1:])
