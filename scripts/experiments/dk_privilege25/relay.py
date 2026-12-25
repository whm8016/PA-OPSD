"""File rendezvous with the local reviewer. No API credentials on the GPU host."""
import hashlib
import json
import time
from pathlib import Path

def apply_notes(rows, drafts, tokenizer, step):
    batch = [dict(id=x["id"], tokens=tokens, reply=tokenizer.decode(tokens,skip_special_tokens=True))
             for x,tokens in zip(rows,drafts,strict=True)]
    root=Path("result")
    request=root/f"request_{step:02}.json"
    text=json.dumps(batch,ensure_ascii=False)
    pending=request.with_suffix(".pending")
    pending.write_text(text,encoding="utf8")
    pending.replace(request)
    print("waiting for review",step,flush=True)
    answer=Path(f"review_{step:02}.json")
    deadline=time.monotonic()+600
    while not answer.exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Missing current-batch review")
        time.sleep(.4)
    result=json.loads(answer.read_text("utf8"))
    assert result["request"]==hashlib.sha256(text.encode()).hexdigest()
    for x,rec in zip(rows,result["entries"],strict=True):
        assert x["id"]==rec["id"] and len(rec["note"])<=360 and "<|" not in rec["note"]
        x["teacher"][-1]["content"]+=rec["note"]
    (root/answer.name).write_bytes(answer.read_bytes())
    print("reviewed",step,sum(bool(r["note"]) for r in result["entries"]),flush=True)
