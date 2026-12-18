"""Post hoc only. The file is never imported by training or inference code."""

import sys
from pathlib import Path
import numpy as np
from .policy import OLD, ROOT, load, read, dump, sha
from ..study_cards.tutor_vector.encode import MODEL, clean


def run(out):
    import torch
    from transformers import AutoTokenizer, AutoModel

    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    out.mkdir()
    root = out.parent
    reports = root / "score01"
    protocol = load(reports / "receipts.json")["protocol"]
    f = (
        ROOT
        / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle/gold.jsonl"
    )
    cfg = load(OLD / "encode01/config.json")
    assert sha(f) == protocol["gold"]
    assert sha(MODEL / "model.safetensors") == cfg["weight"]
    for k, v in cfg["tokenizer"].items():
        assert sha(MODEL / k) == v
    gold = read(f)
    assert (
        [r["_key"] for r in gold]
        == protocol["ids"]
        == [r["id"] for r in read(reports / "1216.jsonl")]
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = (
        AutoModel.from_pretrained(MODEL, local_files_only=True, use_safetensors=True)
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    ts = [clean(r["content"]) for r in gold]
    sizes = [len(t) for t in tok(ts, truncation=False)["input_ids"]]
    vec = []
    with torch.inference_mode():
        for start in range(0, 140, 24):
            batch = tok(
                ts[start : start + 24],
                padding=True,
                max_length=512,
                truncation=True,
                return_tensors="pt",
            )
            v = model(**batch).last_hidden_state[:, 0]
            vec.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    arr = np.concatenate(vec)
    assert arr.shape == (140, 512) and np.allclose(np.linalg.norm(arr, axis=1), 1)
    np.save(out / "references.npy", arr)
    dump(
        out / "meta.json",
        dict(
            ids=protocol["ids"],
            weight=cfg["weight"],
            gold=sha(f),
            sizes=sizes,
            locked=sha(reports / "summary.json"),
            sha=sha(out / "references.npy"),
            api=0,
            updates=0,
        ),
    )
    print(arr.shape, max(sizes), sum(s > 512 for s in sizes))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
