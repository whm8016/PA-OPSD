"""Exercise numeric and knowledge concept rendering with source cases only."""

from pathlib import Path

import run as r
from cases import rows
from learn import read

import external

r.init()
r.restore(Path(read("../round03/state.json")["parent"]))
xs = rows("source1")[:6]
r.evaluate(xs, "source")
for x in xs:
    x["skill"] = x["k"]
    x["concepts"] = [z[1] for z in x["history"]]
external.evaluate(xs, "source")
assert len(read("source_kc.json")) == len(xs)
print("source smoke OK")
