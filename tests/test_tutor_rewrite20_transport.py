"""Operate only on synthetic outgoing tarballs and a local, returned E smoke archive."""

import tarfile
import pytest
from scripts.experiments.tutor_admission20 import __main__ as a
from scripts.experiments.tutor_rewrite20 import __main__ as w
from scripts.experiments.tutor_evolve20 import R as E, sha, read, dump


@pytest.mark.parametrize("module", [a, w])
@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "extra",
        "script",
        "code",
        "missing",
        "archive",
        "command",
        "absent_receipt",
    ],
)
def test_transport(tmp_path, module, fault):
    job = tmp_path / "check"
    p = job / "payload"
    p.mkdir(parents=True)
    block = p / "gpu.py"
    block.write_text("synthetic", "utf8")
    cfg = {"sha": {"gpu.py": sha(block)}}
    dump(p / "bind.json", cfg)
    launch = p / "launch.sh"
    if fault != "missing":
        launch.write_text("mock command\n", "utf8")
    if fault == "extra":
        (p / "second.sh").write_text("not requested", "utf8")
    path = job / "send.tgz"
    with tarfile.open(path, "w:gz") as t:
        for f in p.iterdir():
            t.add(f, arcname=f.name)
    if fault != "absent_receipt":
        dump(
            job / "launched.json",
            dict(
                sha=sha(path),
                command="other command" if fault == "command" else "mock command",
            ),
        )
    if fault == "archive":
        with path.open("ab") as f:
            f.write(b"bad")
    if fault == "script":
        launch.write_text("mock command\nextra command\n", "utf8")
    if fault == "code":
        block.write_text("tampered", "utf8")
    if fault == "none":
        module.validate_transport(job, cfg)
    else:
        with pytest.raises(AssertionError):
            module.validate_transport(job, cfg)


@pytest.mark.parametrize("module", [a, w])
def test_returned_transport(module):
    j = E / "probe_smoke01"
    if not (j / "verified.json").is_file():
        pytest.skip("No returned E smoke on this checkout")
    module.validate_transport(j, read(j / "payload/bind.json"))
