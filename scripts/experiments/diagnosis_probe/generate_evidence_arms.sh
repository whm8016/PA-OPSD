#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?training output root}" && pwd)
official=$(cd "${2:?pinned official bundle}" && pwd)
model=$(cd "${3:?Qwen base}" && pwd)
py=${4:?vLLM interpreter}
dest=${5:?new inference directory}
mkdir "$dest"
dest=$(cd "$dest" && pwd)
cd "$official"
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OPENAI_API_KEY=EMPTY OPENAI_BASE_URL=http://127.0.0.1:18045/v1
server=
cleanup() {
    code=$?
    trap - EXIT
    if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi
    echo "$code" > "$dest/generation.exit"
    exit "$code"
}
trap cleanup EXIT
"$py" - "$root" "$dest" "$model" <<'PY'
import hashlib, json, sys
from importlib.metadata import version
from pathlib import Path
root, dest, model = map(Path, sys.argv[1:])
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
m=json.loads(Path('manifest.json').read_text())
assert digest(Path('manifest.json'))=='4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861'
assert m['upstream_commit']=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718' and version('vllm')==m['vllm_version']
for k,v in m['files'].items():
    if k.startswith('upstream/') or k in ('inputs.jsonl','gold.jsonl'): assert digest(Path(k))==v,k
assert digest(Path('base_model.json'))=='c450985e7403564655e7ab921b0294335a43066b3aae988647977270d153caba'
pin=json.loads(Path('base_model.json').read_text())
assert all(digest(model/k)==v for k,v in pin['config_and_tokenizer_sha256'].items())
assert all(digest(model/k)==v['sha256'] for k,v in pin['weights'].items())
assert digest(model/'generation_config.json')==pin['generation_config_sha256']
assert digest(model/'model.safetensors.index.json')==pin['weight_index_sha256']
assert not any((model/k).exists() for k in ('chat_template.jinja','chat_template.json','chat_templates'))
receipts={}
for arm in ('current','history'):
    folder=root/'runs'/(arm+'_full')
    r=json.loads((folder/'run_receipt.json').read_text())
    assert r['arm']==arm and not r['smoke'] and r['rows']==420 and r['effective_steps']==105
    assert r['manifest_sha256']==digest(root/'training/manifest.json')
    assert r['base_pin_sha256']==digest(root/'base_model.json')
    assert r['data_sha256']==digest(root/'training'/(arm+'.jsonl'))
    assert all(digest(folder/k)==v for k,v in r['adapter'].items())
    receipts[arm]=r
(dest/'generation_inputs.json').write_text(json.dumps(dict(official=m['upstream_commit'],files=m['files'],
    ids=m['ids'],vllm=version('vllm'),training=receipts,temperature=0,max_tokens=3000),indent=2))
PY
adapters=()
for arm in current history; do
    adapters+=("{\"name\":\"$arm\",\"path\":\"$root/runs/${arm}_full\",\"base_model_name\":\"Qwen2.5-7B-Instruct\"}")
done
"$(dirname "$py")/vllm" serve "$model" --served-model-name Qwen2.5-7B-Instruct \
    --host 127.0.0.1 --port 18045 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 4 \
    --gpu-memory-utilization 0.91 --enable-lora --max-lora-rank 8 --max-cpu-loras 2 \
    --max-log-len 48 --generation-config auto --lora-modules "${adapters[@]}" > "$dest/vllm.log" 2>&1 &
server=$!
for _ in $(seq 1 180); do
    kill -0 "$server"
    if curl -fsS --max-time 3 "$OPENAI_BASE_URL/models" > "$dest/models.json" 2>/dev/null; then break; fi
    sleep 2
done
"$py" - "$dest" "$root" <<'PY'
import json,sys
from pathlib import Path
d,root=map(Path,sys.argv[1:])
models={m['id']:m for m in json.loads((d/'models.json').read_text())['data']}
for arm in ('current','history'):
    assert models[arm]['parent']=='Qwen2.5-7B-Instruct' and Path(models[arm]['root']).resolve()==root/'runs'/(arm+'_full')
PY
for count in 2 140; do
    for arm in current history; do
        name="$dest/${arm}_${count}"
        "$py" -u upstream/eval_ai_tutor.py --input inputs.jsonl --tests gold.jsonl --output "$name.jsonl" \
            --model "$arm" --temperature 0 --max_tokens 3000 --workers 4 --limit "$count" > "$name.log" 2>&1
        "$py" - "$name.jsonl" "$count" <<'PY'
import sys,json
from pathlib import Path
path=Path(sys.argv[1]); n=int(sys.argv[2])
ids=json.loads(Path('manifest.json').read_text())['ids'][:n]
rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
assert len(rows)==n and {r['_key'] for r in rows}==set(ids)
errors=[r['reason'] for r in rows if not r['diagnosis']]
assert all(m.startswith('ERROR: RuntimeError: invalid_output_after_retries:') or "cannot access local variable 'parsed'" in m for m in errors)
if n==2 and len(errors)==2: raise RuntimeError('Both smoke generations failed; inspect original responses')
PY
    done
done
cd "$dest"
sha256sum current_140.jsonl history_140.jsonl > predictions.sha256
"$py" "$root/scripts/experiments/diagnosis_probe/blind_teaching.py" \
    "$root/blind.jsonl" "$root/blind_key.jsonl" "$dest" "$model" > blind_teaching.log 2>&1
