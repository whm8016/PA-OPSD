"""Zero new generations. Quantify observed effects of the reproducibility check."""

import numpy as np
from safetensors.numpy import load_file

from . import ARMS, R, dump, read, rows, sha


def contrast(tag1, tag2):
    first, second = [R / t / "result" for t in (tag1, tag2)]
    verify = [read(R / t / "verified.json") for t in (tag1, tag2)]
    assert (
        verify[0]["start"] == verify[1]["start"]
        and verify[0]["teacher"] == verify[1]["teacher"]
    )
    assert (
        verify[0]["arm"] == verify[1]["arm"]
        and verify[0]["steps"] == verify[1]["steps"]
    )
    a, b = [
        load_file(str(x / "adapter/adapter_model.safetensors")) for x in (first, second)
    ]
    assert a.keys() == b.keys()
    count = 0
    l2 = 0.0
    peak = 0.0
    n = 0
    for key, v in a.items():
        x = v.astype(np.float64) - b[key]
        count += int(np.count_nonzero(x))
        n += x.size
        l2 += float(np.sum(x * x))
        peak = max(peak, float(np.abs(x).max()))
    left, right = [rows(x / "responses.jsonl") for x in (first, second)]
    assert all(
        (u["id"], u["prompt"]) == (v["id"], v["prompt"])
        for u, v in zip(left, right, strict=True)
    )
    short = verify[0]["steps"] == 1
    rr = [rows(x / "rollouts.jsonl") for x in (first, second)]
    assert all(
        u["id"] == v["id"] and all(u[k] == v[k] for k in ("teacher", "prompt", "gold"))
        for u, v in zip(*rr, strict=True)
    )
    return dict(
        pair=[tag1, tag2],
        per_param_l2=l2**0.5,
        changed=count,
        n=n,
        max_abs=peak,
        first_batch_equal=rr[0][:4] == rr[1][:4],
        first_step_identical=rows(first / "steps.jsonl")[0]
        == rows(second / "steps.jsonl")[0],
        rollout_token_changes=sum(u["tokens"] != v["tokens"] for u, v in zip(*rr)),
        development_count=len(left),
        development_token_changes=sum(
            u["tokens"] != v["tokens"] for u, v in zip(left, right)
        ),
        before_match=sha(first / "before.jsonl") == sha(second / "before.jsonl")
        if short
        else None,
    )


def main():
    pairs = []
    for arm in ARMS:
        for i, j in [(1, 2), (2, 3)]:
            v = contrast("smoke_" + arm + f"0{i}", "smoke_" + arm + f"0{j}")
            if i == 2:
                assert (
                    v["changed"] == v["development_token_changes"] == 0
                    and v["first_step_identical"]
                )
            pairs.append(v)
    pairs.append(contrast("a01", "a02"))
    dump(R / "reproducibility.json", dict(pairs=pairs, scored=["a02", "b02"], api=0))
    print(*pairs, sep="\n")


if __name__ == "__main__":
    main()
