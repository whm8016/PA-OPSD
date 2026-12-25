"""Read back archived 7B drafts, expert edits and actual training masks on CPU."""
import argparse
import json
import statistics
import traceback
from collections import Counter
from pathlib import Path

from . import BASE, DK, PANEL, REF, ROOT, dump, engine, lines, material, parts, prompt, read, rows, sha


TRIAL = ROOT.parent / "paper21_20261220_r1"
PACK = ROOT / "pack01"
AUDIT = ROOT / "audit01/read.jsonl"
JOBS = ROOT / "plan01/jobs.jsonl"


def locate(draft, segment, quote):
    """Return the smallest original token interval covering the literal quote."""
    text = segment["text"]
    offset = text.find(quote)
    if not quote or offset < 0 or text.find(quote, offset + 1) >= 0:
        raise ValueError("Missing or ambiguous quote within reported segment")
    start = segment["start"] + offset
    stop = start + len(quote)
    assert draft["content"][start:stop] == quote
    edges = [(0, 0)]
    for n in range(1, len(draft["tokens"]) + 1):
        prefix = engine().decode(draft["tokens"][:n], skip_special_tokens=False)
        if not draft["content"].startswith(prefix) or "\ufffd" in prefix:
            continue
        edges.append((len(prefix), n))
        if len(prefix) >= stop:
            break
    left, begin = max(x for x in edges if x[0] <= start)
    right, end = min(x for x in edges if x[0] >= stop)
    assert segment["k"] <= begin < end
    return dict(chars=[start, stop], tokens=[begin, end], exact_edges=(start, stop) == (left, right),
                covered=draft["content"][left:right], quote=quote)


def replay(out):
    assert __debug__
    panel = material()
    receipt = read(PACK / "verified.json")
    review_receipt = AUDIT.with_name("verified.json")
    assert sha(review_receipt) == receipt["audit"]
    assert sha(AUDIT) == read(review_receipt)["read_sha"]
    assert sha(PACK / "index.jsonl") == receipt["index"]
    for arm in ("first", "fallback"):
        assert sha(PACK / f"{arm}.jsonl") == receipt["arms"][arm]["sha"]
    sources = [PANEL, DK / "draft.jsonl", JOBS, AUDIT, review_receipt, PACK / "index.jsonl",
               PACK / "first.jsonl", PACK / "fallback.jsonl", PACK / "verified.json"]
    runs = {}
    for arm in ("first", "demo", "jointdk"):
        folder = TRIAL / f"{arm}_fit01"
        check = read(folder / "verified.json")
        assert check["unmodified_teacher"] == BASE and check["min_change"] > 0
        assert (check["fit"], check["steps"], check["n"]) == (128, 32, 140)
        sources.extend([folder / "verified.json", folder / "result/rollouts.jsonl"])
        runs[arm] = rows(folder / "result/rollouts.jsonl")
    supervision = TRIAL / "jointdk_fit01/result/supervision.jsonl"
    step_log = TRIAL / "jointdk_fit01/result/steps.jsonl"
    sources.extend([supervision, step_log, Path(__file__)])
    manifest = {str(p): sha(p) for p in sources}
    dump(out / "inputs.json", manifest)
    traces = []
    items = zip(panel, rows(JOBS), rows(AUDIT), rows(PACK / "index.jsonl"),
                rows(PACK / "first.jsonl"), rows(PACK / "fallback.jsonl"),
                runs["first"], runs["demo"], runs["jointdk"], strict=True)
    for i, (example, job, expert, index, target, fallback, actual, demo, joint) in enumerate(items):
        data, draft, _, _ = example
        assert all(x["id"] == data["id"] for x in (job, expert, index, target, fallback, actual, demo, joint))
        assert i == job["i"] == expert["i"] == index["i"]
        assert job["parts"] == parts(draft)
        assert actual["prompt"] == demo["prompt"] == joint["prompt"] == draft["prompt"]
        assert joint["teacher"] == prompt(target["teacher"])
        assert demo["tokens"] == joint["gold"] == fallback["gold"]
        assert abs(joint["weight"] - 0.5) < 3e-8
        assert target["gold"] == actual["tokens"] and target["keep"] == actual["keep"]
        mask = actual["keep"]
        assert all((grad > 0 if keep else grad == 0)
                   for grad, keep in zip(actual["ce_gradient"], mask, strict=True))
        trace = dict(i=i, id=data["id"], question=expert["qid"], status=expert["reason"],
                     accepted=index["decision"] == "C", direct_tokens=sum(mask))
        trace["teacher_requires_selection"] = "从中选" in target["teacher"][-1]["content"]
        trace["demo_brackets"] = bool(REF.search(engine().decode(joint["gold"])))
        v = expert["v"]
        if v and v["bound"]:
            segment = job["parts"][v["at"] - 1]
            trace["match"] = locate(draft, segment, v["quote"])
            trace["cut"] = segment["k"]
        if trace["accepted"]:
            cut = trace["cut"]
            assert cut == expert["cut"] == index["cut"] == mask.index(1)
            assert draft["tokens"][:cut] == target["gold"][:cut]
            stop = cut + sum(mask)
            assert mask[cut:stop] == [1] * sum(mask) and not any(mask[stop:])
            assert engine().decode(target["gold"][cut:stop], skip_special_tokens=False) == v["first"]
            different = next((n for n in range(cut, min(stop, len(draft["tokens"])))
                              if draft["tokens"][n] != target["gold"][n]), None)
            trace.update(first_difference=different, corrected=v["first"], segment=segment["text"],
                         prompt_length=len(actual["prompt"]), direct_range=[cut, stop],
                         first_logit=len(actual["prompt"]) + cut - 1,
                         before_gradient=actual["ce_gradient"][cut-1] if cut else None,
                         first_gradient=actual["ce_gradient"][cut],
                         old_id=draft["tokens"][cut], new_id=target["gold"][cut])
        else:
            assert target == fallback
        traces.append(trace)
    lines(out / "positions.jsonl", traces)
    steps = rows(supervision)
    assert len(steps) == 32 and all(s["teacher_gradients"] == 0 and s["student_change"] > 0 for s in steps)
    # Check the logged cosine independently against the aggregate pre-clip norm.
    discrepancies = []
    for step, log in zip(steps, rows(step_log), strict=True):
        assert log["batch"] == step["number"] and step["method"] == "forward"
        ce, kd = step["ce_norm"], step["kd_norm"]
        cosine = (log["grad"]**2 - ce**2 - kd**2) / (2 * ce * kd)
        discrepancies.append(abs(cosine - step["cosine"]))
    assert max(discrepancies) < 1e-5
    chosen = [t for t in traces if t["accepted"]]
    located = [t for t in traces if "match" in t]
    assert len(traces) == 128 and len(chosen) == receipt["count"]["C"]
    assert all(sha(Path(p)) == sig for p, sig in manifest.items())
    result = dict(rows=len(traces), api=0, gpu=0, status=dict(Counter(t["status"] for t in traces)),
                  located=len(located), exact_edges=sum(t["match"]["exact_edges"] for t in located),
                  selected=len(chosen), fallback=len(traces) - len(chosen),
                  greeting=sum(t["cut"] == 3 for t in chosen),
                  match_after_cut=sum(t["cut"] < t["match"]["tokens"][0] for t in chosen),
                  same_first_token=sum(t["old_id"] == t["new_id"] for t in chosen),
                  edit_tokens=sum(t["direct_tokens"] for t in chosen),
                  all_tokens=sum(t["direct_tokens"] for t in traces),
                  average_gradients={k: statistics.mean(s[k] for s in steps)
                                     for k in ("ce_norm", "kd_norm", "cosine")},
                  negative_cosine_steps=sum(s["cosine"] < 0 for s in steps),
                  max_cosine_discrepancy=max(discrepancies),
                  selection_prompts=sum(t["teacher_requires_selection"] for t in traces),
                  demos_with_brackets=sum(t["demo_brackets"] for t in traces),
                  positions_sha=sha(out / "positions.jsonl"))
    dump(out / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=False)
    try:
        replay(folder)
    except Exception:
        (folder / "failed.log").write_text(traceback.format_exc(), encoding="utf8")
        raise
