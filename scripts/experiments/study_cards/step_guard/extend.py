"""Re-read two additional prompt conditions using exactly the original CPU encoder."""
import sys
from pathlib import Path
from unittest.mock import patch
from .learn import BASE,read,sha,load,digest,verify,save

BRIDGE=BASE.parent/'plan_bridge_20261216_r1'
ARMS=('joint314','sft314','blankjoint','blanksft')
def records():
    src=BASE/'encode01/dev'
    verify(src)
    base=read(src/'input.jsonl')[::6]
    inputs=[BRIDGE/a/'responses.jsonl' for a in ARMS]
    raw=[read(p) for p in inputs]
    items=[]
    assert len(base)==140 and all(len(z)==140 for z in raw)
    for j,z in enumerate(base):
        assert j==z['j'] and all(a[j]['id']==z['id'] for a in raw)
        if z['image']:continue
        for i,a in enumerate(raw):
            text=a[j]['content']
            assert text.strip()
            items.append(dict(z,i=i,digest=digest(text),steps=[s for s in text.splitlines() if s.strip()]))
    assert len(items)==344
    files=[Path(__file__),BASE/'自然稿迁移约定.md',src/'done.json',*inputs]
    return items,{str(p):sha(p) for p in files}
def run(key,short):
    from . import encode
    out=BASE/key
    src,lock=records()
    if not short:assert load(BASE/'transfer_probe02/transfer.json')['sources']==lock
    with patch.object(encode,'prepare',return_value=src):
        encode.run(out,short)
    assert records()==(src,lock)
    done=verify(out)
    assert done['lock']==load(BASE/'encode01/done.json')['lock']
    assert done['n']==(2 if short else 344)
    if not short:
        assert read(out/'rows.jsonl')[:2]==read(BASE/'transfer_probe02/rows.jsonl')
    save(out/'transfer.json',dict(sources=lock,done=sha(out/'done.json'),arms=ARMS))
if __name__=='__main__':
    assert sys.argv[1] in ('short','full')
    run(sys.argv[2],sys.argv[1]=='short')
