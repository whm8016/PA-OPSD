"""Frozen Chinese embeddings. No labels, results, dates, memory questions, IDs or solutions."""

import re
from pathlib import Path

import numpy as np

from .experiment import data, dump, inputs, start

MODEL = Path("data/pa_opsd/bge-small-zh-v1.5/7999e1d3359715c523056ef9478215996d62a620")


def body(t):
    s = t.split("\n知识点:")[0].split("\n", 1)[1]
    s = re.sub(r"question_\d+-image_\d+", "图", s)
    return re.sub(r"^(单选|填空|解答|多选):\s*|\$", "", s).strip()


def run(out):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .features import packet

    torch.set_num_threads(4)
    source = data.read_json(MODEL / "source.json")
    sha = next(
        s["lfs"]["sha256"]
        for s in source["siblings"]
        if s["rfilename"] == "model.safetensors"
    )
    assert data.digest(MODEL / "model.safetensors") == sha
    R, raw = inputs()
    texts = set()
    for row, r in zip(raw, R, strict=True):
        c, h = packet.tb.cc.unpack(row)
        texts.add(body(c))
        texts.update(
            body(h[x["pos"] - 1])
            for x in r["pool"]
            if x["x"][3] or x["pos"] in r["base"]["bm25"]
        )
    texts = sorted(texts, key=lambda x: (len(x), x))
    dump(
        out / "config.json",
        {
            "model": source["id"],
            "version": source["sha"],
            "weights": sha,
            "ids": [r["id"] for r in R],
            "n": len(texts),
            "device": "cpu",
            "max_length": 256,
            "torch": torch.__version__,
        },
    )
    print("encoding", len(texts), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = (
        AutoModel.from_pretrained(MODEL, local_files_only=True, use_safetensors=True)
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    vectors = []
    sizes = []
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            enc = tok(
                texts[i : i + 32],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            x = model(**enc).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(x, dim=1).numpy())
            sizes.extend(enc.attention_mask.sum(1).tolist())
            if i % 512 == 0:
                print(i, flush=True)
    dump(out / "texts.json", texts)
    dump(out / "sizes.json", sizes)
    v = np.concatenate(vectors)
    assert len(v) == len(texts) and np.allclose(np.linalg.norm(v, axis=1), 1)
    np.save(out / "embedding.npy", v)


if __name__ == "__main__":
    start(run)
