from types import SimpleNamespace
from copy import deepcopy
import pytest
from scripts.experiments.tutor_rewrite20 import (
    gpu,
    blind,
    panel,
    read,
    rows,
    sha,
    dump,
    lines,
)
from scripts.experiments.tutor_rewrite20 import __main__ as local
from scripts.experiments.tutor_evolve20.lesson import prompt, engine


@pytest.fixture(scope="module")
def setup():
    return panel.bind()


def test_boundaries(setup):
    cases, jobs = setup
    assert [len(cases), len(jobs)] == [37, 37]
    assert sum(c["own"] and c["dk"] for c in cases) == 28
    assert [c["original_i"] for c in cases if not c["clean"]] == [
        7,
        13,
        14,
        18,
        20,
        31,
        39,
        40,
        50,
        51,
        55,
        56,
        66,
        67,
        74,
        98,
        102,
        117,
        124,
    ]
    fake = SimpleNamespace(op=SimpleNamespace(ids=lambda tok, c: prompt(c)))
    for offset in range(0, 37, 12):
        batch = jobs[offset : offset + 12]
        assert (
            gpu.validate(batch, SimpleNamespace(eos_token_id=151645), fake)
            == batch[0]["width"]
        )
    for x, j in zip(cases, jobs, strict=True):
        assert x["retained"] and x["retained"][-1] in "。？！!?\n"
        assert len(x["retained"]) <= x["start"] <= x["anchor"]["offset"]
        assert x["old"].startswith(x["retained"])
        assert x["cut"] + x["remaining"] == 192
        assert x["old_tokens"][: x["cut"]] == j["prefix"]
        assert "teacher" not in j and "old_tokens" not in j
        for a in ("own", "dk"):
            assert (j["prompts"][a] == j["prompts"]["generic"]) == (not x[a])
    assert [min(c["cut"] for c in cases), max(c["cut"] for c in cases)] == [16, 137]


def test_causal_replay():
    import torch

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(
                torch.zeros(1, device="cpu"), requires_grad=False
            )
            self.sequences = []

        def forward(self, input_ids, logits_to_keep, use_cache):
            assert use_cache is False and input_ids.device.type == "cpu"
            self.sequences.append(input_ids[0].tolist())
            cumulative = input_ids.cumsum(-1) % 12
            return SimpleNamespace(
                logits=torch.nn.functional.one_hot(cumulative, num_classes=12)[
                    :, -logits_to_keep:
                ].float()
            )

    net = Fake()
    with torch.inference_mode():
        y = gpu.check_pair(net, [4, 1, 2], [1, 2], [7, 2, 4])
    assert net.sequences == [[4, 1, 2, 7, 2], [1, 2, 7, 2]]
    assert (
        y["first_t"] == 2
        and y["first_s"] == 1
        and y["delta"] == pytest.approx([1, 1, 1])
    )
    assert not net.p.requires_grad and net.p.grad is None


def test_row_stops_with_same_pad_width():
    import torch

    class Mock(torch.nn.Module):
        generation_config = SimpleNamespace(eos_token_id=[11, 12])

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1, device="cpu"))

        def generate(
            self, inputs, attention_mask, max_new_tokens, stopping_criteria, **kw
        ):
            assert inputs.shape == (12, 6) and attention_mask[0].tolist() == [
                0,
                0,
                0,
                0,
                1,
                1,
            ]
            assert kw == dict(use_cache=True, do_sample=False, pad_token_id=11)
            done = torch.zeros(12, dtype=torch.bool)
            for i in range(max_new_tokens):
                v = torch.where(done, 11, 3)
                if i == 0:
                    v[4] = 12
                inputs = torch.cat([inputs, v[:, None]], dim=1)
                done |= stopping_criteria(inputs, None) | (v == 12)
            return inputs

    seq, stops = gpu.generate(
        Mock(), [[1, 2]] * 12, SimpleNamespace(eos_token_id=11), 6, list(range(1, 13))
    )
    assert (
        stops == [11, 12]
        and seq[4] == [12]
        and [len(s) for s in seq] == [1, 2, 3, 4, 1, 6, 7, 8, 9, 10, 11, 12]
    )


def fake_outputs(jobs):
    out = []
    for j in jobs:
        y = {k: j[k] for k in ("i", "id", "width", "batch")}
        y["outputs"] = {}
        for a in gpu.ARMS:
            p = j["prompts"][a] + j["prefix"]
            s = j["prompts"]["public"] + j["prefix"]
            z = [19, 151645] if a == "public" else [151645]
            t = [-0.5] * len(z)
            v = [0.0] * len(z)
            y["outputs"][a] = dict(
                prompt=p,
                tokens=z,
                content=engine().decode(z, skip_special_tokens=True),
                teacher=t,
                student=t,
                delta=v,
                first_t=len(p) - 1,
                first_s=len(s) - 1,
            )
        out.append(y)
    return out


def test_reject_bad_data(setup):
    c, j = setup
    out = fake_outputs(j)
    assert local.validate(c, j, out, [151645]) == 9
    for k, v in [
        ("first_t", 0),
        ("first_s", 0),
        ("teacher", [-2.0]),
        ("prompt", []),
        ("delta", [1.0]),
        ("tokens", [151645, 151645]),
    ]:
        fake = deepcopy(out[:12])
        fake[0]["outputs"]["own"][k] = v
        with pytest.raises((AssertionError, ValueError)):
            local.validate(c[:12], j[:12], fake, [151645])


def test_blind(setup):
    c, j = setup
    out = fake_outputs(j)
    sheet, edges = blind.pack(c, out, [151645], b"secret")
    sheet2, _ = blind.pack(c, out, [151645], b"different")
    assert len(sheet) == 74 and len(edges) == 185 and sheet != sheet2
    assert not any(
        {"id", "i", "arm", "teacher", "comments", "original_i", "case"} & set(b)
        for b in sheet
    )
    labels = "\n".join(
        f"{b['key']} {'R1000' if b['suffix'] else 'U0100'} test" for b in sheet
    )
    assert sum(t["strict"] for t in blind.parse(labels, sheet).values()) == 37
    with pytest.raises(AssertionError):
        blind.parse(labels.replace("U0100", "R1000"), sheet)
    with pytest.raises(AssertionError):
        blind.parse(labels + "\n001 P0010 duplicate", sheet)


def test_smoke_full_gate(setup, tmp_path, monkeypatch):
    monkeypatch.setattr(local, "R", tmp_path)
    monkeypatch.setattr(local, "bind", lambda: setup)
    with pytest.raises(RuntimeError):
        local.smoke_source(False)
    c, j = setup
    for smoke in (True, False):
        job = tmp_path / ("short" if smoke else "full")
        job.mkdir()
        local.prepare(job, smoke)
        p = job / "payload"
        cfg = read(p / "bind.json")
        n = cfg["n"]
        folder = job / "result"
        folder.mkdir()
        lines(folder / "rewrites.jsonl", fake_outputs(j[:n]))
        ctrl = 3 if smoke else 9
        dump(
            folder / "done.json",
            dict(
                stage="probe",
                steps=0,
                api=0,
                smoke=smoke,
                n=n,
                responses=n * 5,
                batches=[12] if smoke else [12, 12, 12, 1],
                seed=42,
                arms=list(gpu.ARMS),
                bind=sha(p / "bind.json"),
                warm=cfg["parent"],
                base=cfg["revision"],
                files=9,
                params=392,
                deterministic=True,
                stops=[151645],
                controls=ctrl,
                repeats=ctrl,
                seconds=0,
            ),
        )
        (job / "return.tar").write_bytes(b"mock zero gpu")
        dump(
            job / "returned.json",
            dict(
                exit=0,
                archive=sha(job / "return.tar"),
                files={f.relative_to(job).as_posix(): sha(f) for f in folder.iterdir()},
            ),
        )
        import tarfile

        launch = job / "payload/launch.sh"
        launch.write_text("mock command\n", "utf8")
        with tarfile.open(job / "send.tgz", "w:gz") as tgz:
            for file in launch.parent.iterdir():
                tgz.add(file, arcname=file.name)
        dump(
            job / "launched.json",
            dict(command="mock command", sha=sha(job / "send.tgz")),
        )
        local.verify(job)
        assert read(job / "verified.json")["ok"]
    sheet = rows(job / "blind.jsonl")
    marks = job / "marks.txt"
    marks.write_text(
        "\n".join(
            f"{b['key']} {'R1000' if b['suffix'] else 'U0100'} fake" for b in sheet
        ),
        "utf8",
    )
    blind.unlock(job, marks, job / "audit")
    result = read(job / "audit/metrics.json")
    assert [x["n"] for x in result.values()] == [37, 28, 18, 16, 1]
    assert result["main"]["by_arm"]["public"]["strict"] == 37
    assert result["main"]["paired"]["public-generic"] == dict(win=37, loss=0, tie=0)
