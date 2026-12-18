"""Extra generation retains the previous GPU binding and the public sequence multiset."""

from pathlib import Path

import bitsandbytes
import peft
import torch
import transformers
from shared_first import change
from write_cross import data, decode, op, reduce_mlp_peak, weights


def run():
    assert __debug__
    dest = Path("extra")
    dest.mkdir()
    bind = data.read_json(Path("probe/ok.json"))["binding"]
    assert all(
        data.read_json(Path(s) / "ok.json")["binding"] == bind
        for s in ["formal", "reverse"]
    )
    cfg = data.read_json(Path("extra_config.json"))
    assert all(data.digest(Path(k)) == v for k, v in cfg["sha"].items())
    assert data.digest(Path("job.tgz")) == cfg["prior"]
    assert data.digest(Path("write_cross.py")) == bind["code"]
    assert data.digest(Path("panel.jsonl")) == bind["panel"]
    panel = data.read_jsonl(Path("panel.jsonl"))
    jobs = data.read_jsonl(Path("extra.jsonl"))
    assert len(jobs) == 140
    for i, r in enumerate(jobs):
        a, b = panel[i * 5 : i * 5 + 2]
        assert (
            r["public"] == change(a, b)
            and r["prediction"] == b["prediction"]
            and r["i"] == i
            and r["id"] == b["id"]
        )
    rows = [j for j in jobs if j["source"] == "E"]
    assert len(rows) == cfg["n"] > 0
    base = Path.home() / "opsd-bupt/models/qwen2.5-7b-instruct-a09a354"
    lora = Path("../grounded_opd_bupt_20261215_r1/uniform/adapter")
    assert op.verified_base(Path("pin"), base)["base_revision"] == bind["base"]
    assert data.digest(lora / "adapter_model.safetensors") == bind["adapter"]
    assert [
        torch.__version__,
        transformers.__version__,
        peft.__version__,
        bitsandbytes.__version__,
    ] == bind["versions"]
    assert bind["gpu"] == torch.cuda.get_device_name()
    data.write_json(
        dest / "config.json",
        {"binding": bind, "extra": cfg, "ids": [j["id"] for j in rows]},
    )
    tok = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = op.baseline.new_student(base)
    reduce_mlp_peak(model, training_only=True)
    peft.set_peft_model_state_dict(model, weights(lora), adapter_name="default")
    model.eval().requires_grad_(False)
    expected = weights(lora)

    def check():
        got = peft.get_peft_model_state_dict(model, adapter_name="default")
        assert not any(p.requires_grad for p in model.parameters())
        assert len(got) == 392 and got.keys() == expected.keys()
        assert all(torch.equal(p.cpu(), expected[k]) for k, p in got.items())

    check()
    decode(model, tok, rows, dest, None, "extra")
    check()
    data.write_json(
        dest / "ok.json",
        {
            "binding": bind,
            "extra": cfg,
            "n": len(rows),
            "verified": True,
            "sha": data.digest(dest / "responses.jsonl"),
        },
    )


if __name__ == "__main__":
    run()
