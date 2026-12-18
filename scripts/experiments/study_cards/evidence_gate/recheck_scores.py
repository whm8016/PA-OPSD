"""Replay raw judge outputs through the unchanged parser, independently recalc missing bounds and cell means."""
from pathlib import Path
import sys,hashlib,json
from collections import Counter
from types import SimpleNamespace as NS
from itertools import product
import numpy as np
assert __debug__
root=Path('outputs/pa_opsd/evidence_gate_20261216_r1').resolve()
dest=root/sys.argv[1]
source=root.parent/"longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
sys.path.insert(0,str(source/"upstream"))
import compute_ai_tutor_eval_metrics as grader
import openai_helper
def load(f):return json.loads(f.read_text("utf8"))
def read(f):return [json.loads(l) for l in f.open(encoding="utf8")]
s=load(dest/"summary.json")
d=root/"model_evaluation"
p=load(d/"config.json")["protocol"]
assert hashlib.sha256(Path(grader.__file__).read_bytes()).hexdigest()==p["scorer"]
jobs=read(root/"model_queue01/jobs.jsonl")
gold={v["_key"]:v["content"] for v in read(source/"gold.jsonl")}
scores={x["slot"]:x for x in read(d/"scores.jsonl")}
raw=read(d/"calls.jsonl")
attempts=[load(f) for f in (d/"attempts").glob("*.json")]
assert len(set(x["slot"] for x in attempts))==len(jobs)==len(raw)==len(attempts)==s['attempts']<=273
assert len({(x["id"],grader._norm_text(x["content"])) for x in jobs})==len(jobs)
assert len({r["response_id"] for r in raw if r.get("status")==200})==sum(r.get("status")==200 for r in raw)
cfg=grader.GradeConfig(p["judge"],0,2500,1,False)
counts=Counter()
for call in raw:
    i=call["slot"]
    if call.get("status")!=200:
        assert i not in scores
        counts["transport" if "transport" in call else "HTTP "+str(call["status"])]+=1
        continue
    job=jobs[i-1]
    reply=NS(choices=[NS(message=NS(content=call["raw"]))])
    client=NS(chat=NS(completions=NS(create=lambda **kwargs:reply)))
    openai_helper._get_openai_client=lambda *_:client
    val,reason,err=grader._grade_content_with_gpt(cfg,grader._norm_text(job["content"]),grader._norm_text(gold[job["id"]]))
    if err or val is None:
        assert i not in scores
        counts["empty_2500" if not call["raw"] and call["usage"]["completion_tokens"]==2500 else "invalid_json_or_score"]+=1
    else:
        assert val==scores[i]["content_scores"] and reason==scores[i]["reason"]
        counts["confirmed"]+=1
paired=read(dest/"paired.jsonl")
def avg(row,key):
    v=row["scores"][key]
    if v is None:return None
    return sum(v[t+"_score"] for t in ["history","strategy","coherence","comprehension"])/4
def check(coefs,stored):
    bounds=[]
    for row in paired:
        missing={row["source"][k] for k in coefs if avg(row,k) is None}
        possible=[]
        for labels in product([1,5],repeat=len(missing)):
            values=dict(zip(sorted(missing),labels))
            possible.append(sum(w*(avg(row,k) or values[row["source"][k]]) for k,w in coefs.items()))
        bounds.append([min(possible),max(possible)])
    assert np.allclose(np.mean(bounds,axis=0),np.array(stored["bounds"])[:,4])
for a in ("uniform","plain","paired"):check({a:1},s["arms"][a])
for pair,v in s["pairs"].items():
    check({pair.split('-')[0]:1,pair.split('-')[1]:-1},v["full"])
receipt=dict(parser=counts,replay_requests=0,mean_bounds_checked=6,attempts=len(attempts),min_spacing=min(np.diff(sorted(x["sent"] for x in attempts))) if len(attempts)>1 else None)
print(receipt)
with (dest/"recheck.json").open("x",encoding="utf8") as f:json.dump(receipt,f,indent=2)
