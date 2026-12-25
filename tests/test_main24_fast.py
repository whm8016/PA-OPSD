from pathlib import Path
import copy

from scripts.experiments.main24 import fast, rows, FIT, HERE


def test_trigger_observes_only_public_records():
    fit=rows(FIT)
    visible=[{"public":x["public"],"id":x["id"]} for x in fit]
    assert sum(bool(fast.trigger(x)) for x in visible)==87
    for x,y in zip(fit,visible,strict=True):
        assert fast.trigger(x)==fast.trigger(y)


def test_source_selection_and_masks():
    inputs,review,refs=fast.create()
    assert inputs==fast.inputs(False)
    assert rows(fast.LOCKED/"review.jsonl")==review and rows(fast.LOCKED/"donors.jsonl")==refs
    assert set(v["i"] for v in refs)==set(fast.SOURCE)
    assert sum(v["cross"] and v["triggered"] for v in review)==74
    assert sum(v["precision_hit"] for v in review)==60
    assert sum(bool(v["supported"]) for v in review)==85
    assert all(not (v["source"] or v["family"] or v["shared"]) for v in review if v["cross"])
    assert sum(x["active"] for x in fast.inputs(True))==3
    for x,y in zip(inputs,review,strict=True):
        assert (x["active"]==y["triggered"])
        n=y["lengths"]
        assert n["lesson"]==n["general"]==n["public"]+56*int(x["active"])
        assert set(x)=={"i","id","prompts","active"}
    for k in ("fast_gpu.py","local_train.py"):
        compile((HERE/k).read_text("utf8"),k,"exec")
