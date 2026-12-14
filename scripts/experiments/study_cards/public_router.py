"""Apply the published 111/140 router to new official-format public prompts."""

import argparse
from pathlib import Path

import joblib
import numpy as np

from . import router_packet as packet

router = packet.router
data = packet.data


class PublicRouter:
    def __init__(self, archive=packet.ROUTER, source=router.SOURCE):
        hashes = data.read_json(archive / "hashes.json")
        files = [
            (archive, packet.ROUTER, "selection.json"),
            (archive, packet.ROUTER, "base_tree.joblib"),
            (source, router.SOURCE, "base.joblib"),
        ]
        for directory, original, name in files:
            if data.digest(directory / name) != hashes[(original / name).as_posix()]:
                raise ValueError("Router artifact mismatch: " + name)
        config = data.read_json(archive / "selection.json")
        if config["primary"] != "base":
            raise ValueError("Expected the official-prefix base router")
        self.config = config["arms"]["base"]["best"]
        self.tree = joblib.load(archive / "base_tree.joblib")
        self.model = joblib.load(source / "base.joblib")

    def predict(self, row):
        public = {"messages": row["messages"][:2]}
        vector, _ = router.qp.vector(public)
        fallback = self.model.predict(np.array([vector], dtype=object)).astype(object)
        classification = packet.decide(
            self.config, self.tree, np.array([router.numeric(vector)]), fallback
        )[0]
        current, history = packet.tb.cc.unpack(public)
        _, card, _ = packet.tb.cc.features(current, history, (np.zeros(0), np.zeros(0)))
        return {
            "id": row["sample_id"],
            "prediction": classification,
            "public": packet.messages(
                current, {"prediction": classification, "card": card}
            ),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    import json

    with args.out.open("x", encoding="utf8") as stream:
        engine = PublicRouter()
        for row in data.read_jsonl(args.input):
            stream.write(json.dumps(engine.predict(row), ensure_ascii=False) + "\n")
