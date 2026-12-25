from .common import *
from ..history_retrieval420.live_gpu import transit
import sys
out=Path(sys.argv[1]);r=out.parent
ssh,scp=transit(21592)
src=f'opsd-bupt/runs/{r.name}/train01_formal/result'
msg=ssh(f"""set -eu
cd {src}
sha256sum adapter/adapter_model.safetensors steps.jsonl rollouts.jsonl config.json
wc -l steps.jsonl rollouts.jsonl generate/responses.jsonl
cat generate/config.json""")
(out/'raw.log').write_text(msg,encoding='utf8')
lines=msg.splitlines()
cfg=json.loads(msg[msg.index('{'):])
assert cfg['adapter_sha256']==lines[0].split()[0] and cfg['manifest']==sha(r/'pack01/v4/manifest.json')
assert cfg['adapter_sha256']!=PIN and cfg['batch_size']==1 and cfg['max_new_tokens']==192
assert [int(l.split()[0]) for l in lines[4:6]]==[105,420]
dump(out/'snapshot.json',dict(sha={q.split()[1]:q.split()[0] for q in lines[:4]},config=cfg,n=int(lines[6].split()[0])))
print(cfg)
