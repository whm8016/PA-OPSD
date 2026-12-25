"""Recover complete graph answers whose evidence fields link multiple valid events."""
from .batch import ROOT, load_rows, read, save, sha
from .critic import context, read_graph, critique


def recovered(row, response):
    choice = response["choices"][0]
    if choice["finish_reason"] != "stop":
        return None
    try:
        graph = read_graph(row, choice["message"]["content"])
    except ValueError:
        return None
    evidence = context(row)
    if not any(a[1] not in evidence for atoms in graph.values() for a in atoms):
        return None
    return graph


def recover():
    rows = load_rows()
    for work in sorted((ROOT / "calls").glob("original_*")):
        if not (work / "exit.json").exists():
            raise RuntimeError("worker running")
        for error in sorted(work.glob("*.error")):
            answer = error.with_suffix(".response")
            if not answer.exists() or read(error)["error"] != "ValueError":
                continue
            claim = read(error.with_suffix(".claim"))
            i = claim["i"]
            row = rows[i - 1]
            if row["i"] != i or claim["messages"] != critique(row, row):
                raise ValueError("source mismatch")
            graph = recovered(row, read(answer))
            if graph is None:
                continue
            dest = ROOT / "original" / f"{i:03d}.json"
            item = dict(i=i, attempt=str(error.with_suffix("").relative_to(ROOT)), data=graph)
            if not dest.exists():
                save(dest, item)
            if read(dest) != item:
                raise ValueError("multiple accepted results")
            receipt = error.with_suffix(".reparsed")
            if not receipt.exists():
                save(receipt, dict(source=sha(answer), parsed=sha(dest)))
            print("recovered", i)


if __name__ == "__main__":
    recover()
