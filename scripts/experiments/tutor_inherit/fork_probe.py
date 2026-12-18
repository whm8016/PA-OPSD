"""Read-only replay on the two saved adapters. Never import step or start an optimizer."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

CHILD = "85413791a7ee801bcba57689cd302e4f1a8b8b944d439a93fb7a35267cef9bd4"
PANEL = "27f5ad534fb6312aa464f531b9c07d76ac45cbe56e547b4b84436105bcafc8ec"
ENGINE = "e93fdaaf84205ba2ef7925cd4ce6f6192226831d7db7008874719eedaf55d5da"
AFTER = "bbbde1a33dd98abeb176e3b67f0aa2c9cc6596d55b0eb4fec92bd48355940c51"


def compare(z, record, emitted):
    k = record["start"]
    old, new = record["old"], record["new"]
    assert old[:k] == new[:k] == emitted[:k] and old[k] != new[k]
    assert z.ndim == 1 and torch.isfinite(z).all()
    prob = z.float().softmax(-1)
    def stats(idx):
        return dict(token=idx, prob=float(prob[idx]), rank=int((z > z[idx]).sum()) + 1,
                    ties=int((z == z[idx]).sum()))
    return dict(position=k+1, emitted=emitted[k], top=int(z.argmax()),
                old=stats(old[k]), target=stats(new[k]),
                gap=float(z[new[k]].float()-z[old[k]].float()))


def losses(fwd, rec):
    new, old = rec["new"], rec["old"]
    a, b, c = rec["start"], rec["new_start"], rec["old_start"]
    assert 0 <= a < b < len(new) and 0 <= a < c < len(old) and new[b:] == old[c:]
    def ce(ids):
        z = fwd(rec["prompt"], ids).float()
        assert len(z) == len(ids) and torch.isfinite(z).all()
        return F.cross_entropy(z, torch.tensor(ids, device=z.device), reduction="none")
    u, v = ce(new), ce(old)
    return dict(repair=float(u[a:b].mean()), guard_new=float(u[b:].mean()),
                guard_old=float(v[c:].mean()))


@torch.no_grad()
def run():
    import engine as e
    from task import read, rows, digest, write
    assert __debug__ and len(sys.argv) == 2 and sys.argv[1].startswith("fork")
    assert digest(e.__file__) == ENGINE and digest(e.D/"manifest.json") == PANEL
    child = Path("../smoke01/result/updated")
    assert digest(child/e.W) == CHILD
    pre, post = Path("../capture01/result/before_train.jsonl"), child.parent/"after_train.jsonl"
    assert digest(pre) == read(e.D/"manifest.json")["capture_sha"] and digest(post) == AFTER
    e.load()
    data, feedback = rows(e.D/"train.jsonl"), rows(e.D/"feedback.jsonl")
    assert len(data) == 5 and [v["i"] for v in feedback] == [2,20]
    idx = [v["id"] for v in data]
    assert len(set(idx)) == 5
    prompts = [e.op.ids(e.tok,v["public"]) for v in data]
    assert all(q == v["prompt"] for q,v in zip(prompts,data,strict=True))
    batch, mask = e.pack(prompts[:4])
    scores = {}
    for name, path, archive in [("parent",e.START,pre),("child",child,post)]:
        if name == "child":
            e.restore(path)
        e.net.eval()
        assert not any(m.training for m in e.net.modules())
        ref = rows(archive)
        assert [r["id"] for r in ref] == idx and [r["prompt"] for r in ref] == prompts
        with torch.autocast("cuda",dtype=torch.bfloat16):
            g = e.net.generate(batch,attention_mask=mask,max_new_tokens=4,do_sample=False,
                               pad_token_id=e.tok.eos_token_id,use_cache=True,
                               return_dict_in_generate=True,output_logits=True)
        tokens = g.sequences[:,batch.shape[1]:].tolist()
        assert tokens == [r["tokens"][:4] for r in ref[:4]]
        scores[name] = []
        for v in feedback:
            j = idx.index(v["id"])
            assert j < 4 and v["start"] == 3 and prompts[j] == v["prompt"]
            scores[name].append(dict(i=v["i"],fork=compare(g.logits[3][j],v,tokens[j]),
                ce=losses(lambda p,y:e.op.logits(e.net,p,y),v)))
        e.audit(path,True)
        write(e.O/(name+".json"),scores[name])
    write(e.O/"done.json",dict(steps=0,mode="eval",entry=digest(__file__),
          parent=e.WEIGHT,child=CHILD,group=idx[:4],scores=scores))


if __name__ == "__main__":
    run()
