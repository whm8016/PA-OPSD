#!/usr/bin/env bash
set -euo pipefail
train="$(realpath "${1:?pass completed training directory}")"
snapshot="${2:?pass new snapshot directory}"
test -s "$train/receipt.json"
test -s "$train/batch_105/adapter/adapter_model.safetensors"
mkdir "$snapshot"
ln "$train/checkpoint.pt" "$snapshot/checkpoint.pt"
ln -s "$train/batch_105/adapter" "$snapshot/adapter"
python3 - "$train" "$snapshot" <<'PY'
import hashlib, json, sys
from pathlib import Path
train, snapshot = map(Path, sys.argv[1:])
summary = json.loads((train/"receipt.json").read_bytes())
if (summary["rows"], summary["batches"]) != (420, 105) or summary["steps"] <= 0:
    raise ValueError(summary)
with (train/"checkpoint.pt").open("rb") as f:
    digest = hashlib.sha256()
    for chunk in iter(lambda: f.read(1048576), b""):
        digest.update(chunk)
receipt = dict(batches=105, rows=420, updates=summary["steps"], supervised_rows=summary["supervised_rows"], checkpoint_sha256=digest.hexdigest())
receipt["adapter_config_sha256"] = hashlib.sha256((snapshot / "adapter/adapter_config.json").read_bytes()).hexdigest()
(snapshot / "receipt.json").write_text(json.dumps(receipt, indent=2))
PY
