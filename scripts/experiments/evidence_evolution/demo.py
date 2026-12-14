"""Render an offline, anonymized trace viewer using saved forced choices only."""

import json
import sys
from pathlib import Path

import numpy as np

from scripts.experiments.evidence_evolution.learn import Panel, digest, save


def cases(root, evidence):
    p = Panel(root, "test")
    data = np.load(evidence / "paths.npz")
    z = data["trained_delete_center"]
    chosen = []
    for mask in (z > 0.01, z < -0.01, z == 0):
        ix = np.flatnonzero(mask)
        chosen.extend(ix[:6])
    result = []
    for i in chosen:
        paths = [data["trained" + key][i, :4] for key in ("0", "1", "blocked")]
        first = paths[0][0]
        assert first == paths[1][0] and first not in paths[2]
        result.append(
            {
                "q": int(p.idx[i, 2]),
                "row": int(i),
                "paths": np.array(paths).tolist(),
                "past": p.q[i].tolist(),
                "y": p.values[i].tolist(),
                "p": p.p[i].tolist(),
                "credit": float(z[i]),
            }
        )
    return result


if __name__ == "__main__":
    b, o = map(Path, sys.argv[1:3])
    o.mkdir(parents=True, exist_ok=False)
    values = [cases(b / "xes01", b / "null_x01"), cases(b / "ed01", b / "null_e01")]
    template = Path(__file__).with_name("demo.html")
    (o / "轨迹回放.html").write_text(
        template.read_text("utf8").replace("/*DATA*/[]", json.dumps(values)),
        encoding="utf8",
    )
    save(
        o / "done.json",
        {
            "counts": list(map(len, values)),
            "script": digest(Path(__file__)),
            "template": digest(template),
        },
    )
