from pathlib import Path
from ..dk_teacher128 import (
    O,
    sha,
    read,
    rows as rows,
    lines as lines,
    dump as dump,
    hidden as hidden,
)

R = O / "replay512_20261221_r1"
P = O / "ic_20261221_r1/prep04"
S = Path(__file__).parent
ORDER = ["M2u", "M2", "M1", "demo", "ce"]
EOS = {151643, 151645}
BATCH = {"M1": 4, "M2": 4, "M2u": 4, "demo": 12, "ce": 12}


def plan():
    c = read(P / "config.json")
    groups = {}
    for f, h in c["source"].items():
        f = Path(f)
        if f.name != "responses.jsonl":
            continue
        assert sha(f) == h
        a = f.parent / "adapter"
        w = sha(a / "adapter_model.safetensors")
        (k,) = [k for k, x in c["weights"].items() if x == w]
        groups[k] = dict(
            old=str(f),
            sha=h,
            weights=w,
            config=sha(a / "adapter_config.json"),
            remote=("" if k in ("ce", "demo") else "adaptive_")
            + a.relative_to(O).as_posix(),
        )
    assert sorted(groups) == sorted(ORDER)
    return dict(
        groups={k: groups[k] for k in ORDER},
        limit=512,
        batch=BATCH,
        updates=0,
        dev=140,
        seed=42,
    )
