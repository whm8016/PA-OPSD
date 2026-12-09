"""Offline paired diagnostic readout, retaining all official failures."""

import argparse
from pathlib import Path

from .slow_cycle_data import digest, read, rows, save, write_rows


def free_eval(folder, run, model, *, privilege=False, eval_arms=None):
    import subprocess
    import sys

    from scripts.experiments.action_distillation.provenance import verified_base

    from .slow_cycle import checked_data

    verified_base(folder, model)
    cfg = checked_data(folder)
    if privilege and cfg.get("experiment") != "diagnosis_privilege_v1":
        raise ValueError("Wrong privilege experiment")
    if read(run / "status.json")["status"] not in (
        "ready_for_official_eval",
        "development_evaluated",
    ):
        raise ValueError("Formal training is not complete")
    if not privilege and not read(run / "gate.json")["passed"]:
        raise ValueError("No admitted teacher")
    ids = [r["id"] for r in rows(folder / "dev.jsonl")]
    from .diagnosis_privilege_data import ARMS

    if eval_arms is None:
        eval_arms = ("base", *ARMS) if privilege else ("base", "gold", "gold_rule")
    for arm in eval_arms:
        adapter = run / arm / "adapter"
        proof = {
            "input": digest(folder / "manifest.json"),
            "base": digest(folder / "base_verification.json"),
            "adapter": None,
            "adapter_config": None,
            "arm": arm,
        }
        if arm != "base":
            proof["adapter"] = digest(adapter / "adapter_model.safetensors")
            proof["adapter_config"] = digest(adapter / "adapter_config.json")
            receipt = read(run / arm / "receipt.json")
            if proof["adapter"] != receipt["adapter_sha256"] or (
                privilege and proof["adapter_config"] != receipt["adapter_config_sha256"]
            ):
                raise ValueError("Wrong adapter")
        marker = run / ("official_" + arm + ".json")
        if marker.exists():
            done = read(marker)
            if (
                done["proof"] != proof
                or digest(run / done["directory"] / "predictions.jsonl")
                != done["sha256"]
            ):
                raise ValueError("Cannot reuse changed generation")
            continue
        attempt = 1
        while (run / f"official_{arm}_{attempt:02}").exists():
            attempt += 1
        dest = run / f"official_{arm}_{attempt:02}"
        cmd = [
            sys.executable,
            "-m",
            "scripts.experiments.opd_evolver.eval_smoke",
            "--bundle",
            str(folder / "official"),
            "--model",
            str(model),
            "--out",
            str(dest),
        ]
        if arm != "base":
            cmd.extend(["--adapter", str(adapter)])
        subprocess.run(cmd, check=True)
        preds = rows(dest / "predictions.jsonl")
        if sorted(r["_key"] for r in preds) != sorted(ids):
            raise ValueError("Unexpected official IDs")
        save(
            marker,
            {
                "proof": proof,
                "directory": dest.name,
                "sha256": digest(dest / "predictions.jsonl"),
            },
        )


def collect(folder, run):
    from .slow_cycle import metrics

    if read(run / "status.json")["status"] == "development_evaluated":
        return
    data = rows(folder / "dev.jsonl")
    keys = [r["id"] for r in data]
    if len(keys) != 86 or len(set(keys)) != 86:
        raise ValueError("Wrong fixed panel")
    all_preds = {}
    output = {}
    for arm in ("base", "gold", "gold_rule"):
        all_preds[arm] = {}
        if (
            arm != "base"
            and digest(run / arm / "adapter/adapter_model.safetensors")
            != read(run / arm / "receipt.json")["adapter_sha256"]
        ):
            raise ValueError("Adapter provenance mismatch")
        marker = read(run / ("official_" + arm + ".json"))
        file = run / marker["directory"] / "predictions.jsonl"
        if digest(file) != marker["sha256"]:
            raise ValueError("Changed official predictions")
        free = rows(file)
        ranked = rows(run / arm / "diagnosis.jsonl")
        for protocol, records, keyfield in (
            ("free", free, "_key"),
            ("constrained", ranked, "id"),
        ):
            by = {r[keyfield]: r for r in records}
            if len(records) != len(keys) or by.keys() != set(keys):
                raise ValueError("Incomplete arm: " + arm)
            guesses = [
                by[k].get("diagnosis" if protocol == "free" else "prediction")
                for k in keys
            ]
            all_preds[arm][protocol] = guesses
            output.setdefault(protocol, {})[arm] = metrics(data, guesses)
    for protocol, results in output.items():
        a = all_preds["gold"][protocol]
        b = all_preds["gold_rule"][protocol]
        orig = all_preds["base"][protocol]
        results["B_vs_A"] = {
            "macro_f1_delta": results["gold_rule"]["macro_f1"]
            - results["gold"]["macro_f1"],
            "fixed": sum(
                x != r["gold"] and y == r["gold"]
                for x, y, r in zip(a, b, data, strict=True)
            ),
            "lost": sum(
                x == r["gold"] and y != r["gold"]
                for x, y, r in zip(a, b, data, strict=True)
            ),
        }
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=run) as td:
            tmp = Path(td) / "paired.jsonl"
            write_rows(
                tmp,
                [
                    {"id": k, "gold_label": r["gold"], "base": z, "A": x, "B": y}
                    for k, r, z, x, y in zip(keys, data, orig, a, b, strict=True)
                ],
            )
            tmp.replace(run / ("paired_" + protocol + ".jsonl"))
    output["scope"] = "diagnosis-only development comparison; no automatic inheritance"
    save(run / "paired_summary.json", output)
    save(
        run / "status.json",
        {"status": "development_evaluated", "examples": len(keys), "inherited": False},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--generate", type=Path, metavar="MODEL")
    a = p.parse_args()
    if a.generate:
        free_eval(a.data, a.run, a.generate)
    collect(a.data, a.run)
