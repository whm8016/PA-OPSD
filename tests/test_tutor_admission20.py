"""CPU-only; touches fixed training files and isolated mock receipts."""

from types import SimpleNamespace
import pytest
from scripts.experiments.tutor_admission20 import (
    panel,
    score,
    gpu,
    report,
    digest,
    read,
    sha,
    rows,
    dump,
    lines,
    BASE,
)
from scripts.experiments.tutor_admission20 import __main__ as run
from scripts.experiments.tutor_evolve20.lesson import prompt, encode, LESSON, PLACEBO


@pytest.fixture(scope="module")
def census():
    return panel.bind()


def test_complete_cohort(census):
    spec, cases, pub, jobs, bank, clusters = census
    assert len(jobs) == len(cases) == len(pub) == 147
    assert digest(pub) == panel.TARGET_PUBLIC
    assert [x["id"] for x in cases] == [x["id"] for x in jobs]
    assert spec["batch_sizes"] == [12] * 12 + [3]
    assert spec["overlap"]["prior"]["either"]["clusters"] == 81
    assert spec["overlap"]["public"]["either"]["clusters"] == 22
    assert spec["source_public_matches"] == 128 and len(bank) == 7
    assert all(
        len(x["events"]) == 199 and all(v["t"] <= x["time"] for v in x["events"])
        for x in cases
    )
    assert sum(len(x["visible"]) for x in cases) == 342
    assert len({x["cluster"] for x in cases}) == 54
    old = rows(panel.SOURCE_IDS)
    assert not {x["id"].split("||")[0] for x in old} & {
        x["id"].split("||")[0] for x in cases
    }
    assert not {x["cluster"] for x in old} & {x["cluster"] for x in cases}
    for x in cases:
        allowed = {clusters[v["q"]] for v in x["events"] if v["t"] < x["time"]} | {
            x["cluster"]
        }
        verified = [w for w in bank if w["i"] in x["strict"]["sources"]]
        assert len(verified) >= 2 and {w["kind"] for w in verified} == {
            "praise",
            "outcome",
        }
        assert len({w["template"] for w in verified}) == len(verified)
        assert all(
            not {clusters[w["old"]], clusters[w["qid"]]} & allowed for w in verified
        )


def test_messages_and_padded_prompt(census):
    _, cases, pub, jobs, *_ = census
    assert sum(x["active"] for x in cases) == 131
    assert sum(not x["active"] for x in cases[:12]) == 2
    assert not any(
        t in LESSON + PLACEBO for t in ("[", "答对", "答错", "答过", "教师备课")
    )
    for x, y, k in zip(cases, pub, jobs, strict=True):
        assert set(k) == {"i", "id", "width", "batch", "chats", "prompts"}
        assert y["public"] == k["chats"]["public"]
        prefix = y["public"][1]["content"]
        assert k["chats"]["generic"][1]["content"] == prefix + (
            PLACEBO if x["active"] else ""
        )
        assert k["chats"]["lesson"][1]["content"] == prefix + (
            LESSON if x["active"] else ""
        )
        assert x["active"] == bool(x["visible"])
        assert (
            x["prompt_lengths"]["lesson"]
            == x["prompt_lengths"]["generic"]
            == x["prompt_lengths"]["public"] + 38 * x["active"]
        )
    stub = SimpleNamespace(op=SimpleNamespace(ids=lambda tok, c: prompt(c)))
    for i in range(0, 147, 12):
        w = gpu.validate(jobs[i : i + 12], None, stub)
        assert all(w == x["width"] for x in jobs[i : i + 12])


def test_boundaries(census):
    _, cases, _, _, bank, clusters = census
    x = cases[104]
    assert x["status"]["3254"] == "mixed" and x["original_i"] == 315

    def metrics(s):
        return score.one(x, dict(content=s, tokens=encode(s) + [151645]), [151645])[
            "metrics"
        ]

    assert metrics("你在[3254]里表现得非常棒！")["wrong_affirmed"] == 0
    assert metrics("你在[3254]里表现得非常棒！")["mixed_praise"] == 1
    assert metrics("刚才你在[657]已经答对了。")["wrong_explicit"] == 1
    assert metrics("你在[657]里已经掌握技巧啦。")["wrong_affirmed"] == 1
    assert metrics("你在[657]里已经掌握技巧啦。")["wrong_explicit"] == 0
    assert metrics("你在[657]里已经算对了吗？")["wrong_affirmed"] == 0
    assert metrics("你在[657]也遇到过这种题。")["wrong_neutral"] == 1
    assert metrics("你在[657]里做错过。")["wrong_contrast"] == 1
    assert metrics("刚才你在[657]里做错过。")["dated_week"] == 1
    assert metrics("你在[3261]里表现得非常棒。")["no_old"] == 1
    assert metrics("看[777777]。")["outside_absent"] == 1
    assert metrics("看[657")["unclosed"] == 1
    assert metrics("看【657】")["nonstandard"] == 1
    assert metrics("看[657]。")["unclosed"] == 0
    before = panel.eligibility(x, x["events"], bank, clusters)
    veto = panel.eligibility(x, x["events"], bank, clusters, [w["quote"] for w in bank])
    assert before["witnessed"] and not veto["witnessed"]


def test_common_width_cpu():
    torch = pytest.importorskip("torch")
    tok = SimpleNamespace(eos_token_id=151645)

    class Dummy:
        generation_config = SimpleNamespace(eos_token_id=[151645, 151643])

        def parameters(self):
            return iter([torch.zeros(1, device="cpu")])

        def generate(
            self,
            ids,
            attention_mask,
            max_new_tokens,
            do_sample,
            pad_token_id,
            use_cache,
        ):
            assert (
                ids.shape == (3, 7)
                and not do_sample
                and use_cache
                and max_new_tokens == 192
            )
            assert ids[0].tolist() == [151645] * 6 + [9]
            assert attention_mask[1].tolist() == [0] * 5 + [1, 1]
            return torch.cat(
                (
                    ids,
                    torch.tensor(
                        [[43, 151645, 151645], [55, 151643, 151645], [23, 12, 151645]],
                        device="cpu",
                    ),
                ),
                dim=1,
            )

    result, stops = gpu.generate(Dummy(), [[9], [8, 7], [6, 5, 4]], tok, 7)
    assert result == [[43, 151645], [55, 151643], [23, 12, 151645]] and stops == [
        151643,
        151645,
    ]


def mock_first(cases, jobs):
    out = []
    for x, y in zip(cases, jobs, strict=True):
        candidate = next((k for k, s in x["status"].items() if s == "错误"), None)
        result = {}
        for a, p in y["prompts"].items():
            s = (
                f"刚才你在[{candidate}]里表现得非常棒！"
                if a != "lesson" and candidate
                else "先读题，想想数量怎么变。"
            )
            result[a] = dict(prompt=p, tokens=encode(s) + [151645], content=s)
        out.append(
            dict(
                i=y["i"], id=y["id"], width=y["width"], batch=y["batch"], outputs=result
            )
        )
    return out


def test_full_fixtures(census):
    _, cases, _, jobs, bank, clusters = census
    simulated = mock_first(cases, jobs)
    assert run.validate(cases, jobs, simulated, [151645]) == 16
    r, people, questions = score.audit(cases, simulated, bank, clusters, [151645])
    assert len(people) == 147 and len(questions) == 54
    assert (
        r["primary"]["net"] == -103
        and r["primary"]["up"] == 0
        and r["primary"]["down"] == 103
    )
    assert r["groups"]["all"]["delta"]["lesson-generic"]["no_old"]["up"] == 103
    assert r["primary"]["ci95"][1] < 0 and "441" in report.render(r)
    fake = mock_first(cases[:12], jobs[:12])
    bad = fake[8]["outputs"]["lesson"]
    bad.update(tokens=[151645], content="")
    with pytest.raises(AssertionError):
        run.validate(cases[:12], jobs[:12], fake, [151645])


def test_local_receipt(tmp_path, monkeypatch, census):
    monkeypatch.setattr(run, "R", tmp_path)
    _, cases, _, jobs, *_ = census
    with pytest.raises(RuntimeError):
        run.smoke_source(False)
    job = tmp_path / "fakecheck"
    job.mkdir()
    run.prepare(job, True)
    cfg = read(job / "payload/bind.json")
    assert cfg["n"] == 12 and cfg["sha"]["gpu.py"] == sha(job / "payload/gpu.py")
    assert rows(job / "payload/jobs.jsonl") == jobs[:12]
    assert {x.name for x in (job / "payload").iterdir()} == {
        "bind.json",
        "base_verification.json",
        "code.zip",
        "gpu.py",
        "jobs.jsonl",
    }
    out = job / "result"
    out.mkdir()
    lines(out / "first.jsonl", mock_first(cases[:12], jobs[:12]))
    dump(
        out / "done.json",
        dict(
            api=0,
            steps=0,
            params=392,
            deterministic=True,
            warm=BASE,
            base=cfg["revision"],
            files=9,
            bind=sha(job / "payload/bind.json"),
            stage="probe",
            smoke=True,
            arms=cfg["arms"],
            n=12,
            seed=42,
            batches=[12],
            responses=36,
            stops=[151645],
            controls=2,
            repeats=2,
            seconds=0,
        ),
    )
    (job / "return.tar").write_bytes(b"synthetic fixture, no remote")
    dump(
        job / "returned.json",
        dict(
            exit=0,
            archive=sha(job / "return.tar"),
            files={f.relative_to(job).as_posix(): sha(f) for f in out.iterdir()},
        ),
    )
    import tarfile

    launch = job / "payload/launch.sh"
    launch.write_text("mock command\n", "utf8")
    with tarfile.open(job / "send.tgz", "w:gz") as tgz:
        for file in launch.parent.iterdir():
            tgz.add(file, arcname=file.name)
    dump(job / "launched.json", dict(command="mock command", sha=sha(job / "send.tgz")))
    run.verify(job)
    assert (
        read(job / "verified.json")["controls"] == 2
        and run.smoke_source(False)["tag"] == "fakecheck"
    )
