"""Score the official 420-row snapshot predictions using the frozen LongTutor protocol."""

import argparse
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import openai

from scripts.experiments.diagnosis_probe import eval_official_labels as evaluation


def score(bundle, dev, snapshot_receipt, result):
    bundle = bundle.resolve()
    prediction = dev / "official_opsd420/official_140.jsonl"
    generation = dev / "generation.json"
    metadata = json.loads(generation.read_bytes())
    snapshot = json.loads(snapshot_receipt.read_bytes())
    digest = evaluation.archive.digest
    if (metadata["training_rows"] != 420 or metadata["samples"] != 140
            or metadata["bundle"] != evaluation.BUNDLE or metadata["prediction"] != digest(prediction)
            or metadata["training"] != digest(snapshot_receipt)
            or snapshot["checkpoint_sha256"] != metadata["checkpoint"]):
        raise ValueError("Returned predictions failed provenance check")

    result.mkdir(exist_ok=True)
    original = openai.OpenAI

    def paced_client(**settings):
        client = original(**settings)
        create = client.chat.completions.create
        lock = threading.Lock()

        def paced(**kwargs):
            with lock:
                for attempt in range(6):
                    time.sleep(3)
                    try:
                        return create(**kwargs)
                    except openai.RateLimitError as exc:
                        with (result / "transport_retries.log").open("a", encoding="utf8") as log:
                            print(time.time(), "429", file=log)
                        if attempt == 5:
                            raise SystemExit("Repeated gateway rate limit")
                        delay = exc.response.headers.get("retry-after", "")
                        time.sleep(max(60, float(delay) if delay.isdigit() else 0))

        client.chat.completions.create = paced
        return client

    with patch.object(openai, "OpenAI", paced_client):
        evaluation.score_predictions(
            bundle, prediction, result, digest(generation), evaluation.dev_inputs(bundle)["ids"],
        )
    return result / "official_summary.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "dev", "snapshot_receipt", "result"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    summary = evaluation.archive.read_json(score(**vars(parser.parse_args())))
    if summary["samples"] != 140 or summary["missing_gold"] or summary["diagnosis"]["total"] != 140:
        raise ValueError("Official diagnosis denominator mismatch")
