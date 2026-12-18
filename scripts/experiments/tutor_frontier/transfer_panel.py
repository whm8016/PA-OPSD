"""External first-step test, held-out identities and sensitive keys retained locally."""

from .prepare import read, save, stem, sha
from .task import stamp
from pathlib import Path
from collections import Counter, defaultdict
import random, sys

p = Path(sys.argv[1])
out = p / sys.argv[2]
out.mkdir()
b = p / "data01/packet"
for f in ("test", "svamp", "xes", "items"):
    (out / (f + ".json")).write_bytes((b / (f + ".json")).read_bytes())
exclude = {
    stem(row["q"])
    for f in b.glob("*.json")
    if f.stem.startswith(("probe", "round", "gate"))
    for row in read(f)
}
source = Path("data/mathtutorbench/stepverify_c80445d/stepverify.json")
records = read(source)
seen = defaultdict(list)
panel = []
keys = {}
for i, x in enumerate(records):
    if stem(x["problem"]) in exclude:
        continue
    steps = x["student_incorrect_solution"]
    assert steps[x["incorrect_index"]].strip() == x["incorrect_step"].strip()
    uid = stamp("step:" + str(i))
    seen[(x["problem"], steps[0])].append(x["incorrect_index"] > 0)
    panel.append(dict(id=uid, q=x["problem"], step=steps[0]))
    keys[uid] = dict(
        index=i,
        group=stamp(stem(x["problem"])),
        correct=x["incorrect_index"] > 0,
        error=x["error_category"],
    )
random.Random(17).shuffle(panel)
print(
    len(records),
    len(keys),
    len(set(v["group"] for v in keys.values())),
    Counter(x["correct"] for x in keys.values()),
    sum(len(set(y)) > 1 for y in seen.values()),
)
save(p / (sys.argv[2] + "_stepkey.json"), keys)
save(out / "step.json", panel)
save(
    out / "manifest.json",
    dict(source=sha(source), files={p.name: sha(p) for p in out.glob("*.json")}),
)
