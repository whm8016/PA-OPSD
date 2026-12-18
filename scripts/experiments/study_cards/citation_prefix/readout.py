"""Paired next-digit logits after one CPU step on the archived trajectories."""
from .local import make, torch, load, read, OLD, op, sha, Path, json, sys
from ..lesson_rank.pack import ALIGN
from ..citation_alias.prepare import TOK
from tokenizers import Tokenizer


@torch.no_grad()
def run(src, trace, out):
    assert __debug__
    out.mkdir()
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(TOK))
    samples = []
    for split, path, official in [
        ("train", OLD / "uniform/rollouts.jsonl", OLD / "panel01/train.jsonl"),
        ("dev", OLD / "uniform/generate/responses.jsonl", ALIGN / "panel01/inputs/dev.jsonl"),
    ]:
        assert sha(path) == load(trace / "summary.json")[split]["42"]["sha"]
        records = {r["id"]: r for r in read(path)}
        for i, (x, z) in enumerate(zip(read(official), read(trace / (split + "42.jsonl")), strict=True), 1):
            pt = z["decision"]
            if not pt:
                continue
            r = records[x["id"]]
            assert z["i"] == i and tok.decode(r["tokens"][:pt["k"]]) == pt["lexical"] + pt["prefix"]
            samples.append((r["prompt"] + r["tokens"][:pt["k"]], pt, dict(
                split=("batch" if i <= 4 and split == "train" else split), i=i, id=x["id"], k=pt["k"])))
    assert len(samples) == 307
    net = make()
    for name in ("parent", "teacher", "evidence"):
        d = src / name if name == "parent" else src / name / "adapter"
        net.load_adapter(d, adapter_name="read_" + name)
        net.set_adapter("read_" + name)
        net.eval()
        for prefix, pt, row in samples:
            y = op.logits(net, prefix, [151645])[0].double()
            row[name] = (y[pt["pos"]].logsumexp(0) - y[pt["neg"]].logsumexp(0)).item()
        print(name, samples[0][-1], flush=True)
    assert abs(samples[0][-1]["parent"] - load(src / "summary.json")["evidence"]["slot"]["student"]) < 2e-6
    summary = {}
    for split in ("batch", "train", "dev"):
        group = [r for _, _, r in samples if r["split"] == split]
        diff = [r["evidence"]-r["teacher"] for r in group]
        summary[split] = dict(n=len(group), mean=sum(diff)/len(diff), higher=sum(x>0 for x in diff),
                              equal=sum(x==0 for x in diff), lower=sum(x<0 for x in diff))
    summary.update(code=sha(Path(__file__)), source=sha(src / "summary.json"), traces=sha(trace / "summary.json"))
    print(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), "utf8")
    (out / "pairs.jsonl").write_text("".join(json.dumps(r)+"\n" for _, _, r in samples), "utf8")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
