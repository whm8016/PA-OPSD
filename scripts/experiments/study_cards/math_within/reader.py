"""CPU-only unprivileged process model, with the historical anchor at row zero."""
from .pack import *
from ..dual_transfer import readout as old
from ..math_weight.pack import digest
import shutil
def pack(out):
    out.mkdir()
    dest=out/'pack01';dest.mkdir()
    assert verify(BASE/'pack01')['api']==0
    dual=old.BASE/'pack01'
    verify(dual)
    data=read(dual/'all.jsonl')
    rows=[dict(read(dual/'drafts.jsonl')[0],j=-1)]
    for t in read(BASE/'pack01/drafts.jsonl'):
        i=int(t['label'][:-1])-1
        z=data[i]
        assert not z['blind'] and i==z['j'] and t['question'].startswith('['+z['qid']+']')
        assert t['digest']==key(t['text'])
        rows.append(dict(j=i,i='abc'.index(t['label'][-1]),question=z['question'],text=t['text'],digest=digest(t['text'])))
    write(dest/'drafts.jsonl',rows)
    shutil.copyfile(BASE/'读出约定.md',out/'预案.md')
    save(dest/'done.json',dict(n=len(rows),code=sha(Path(__file__)),plan=sha(out/'预案.md'),source=sha(BASE/'pack01/done.json'),
        hashes={'drafts.jsonl':sha(dest/'drafts.jsonl')}))
if __name__=='__main__':
    if sys.argv[2]=='pack':pack(BASE/sys.argv[1])
    else:
        assert sys.argv[2]=='math'
        old.BASE=BASE/sys.argv[1]
        with old.torch.inference_mode():old.run(old.BASE/sys.argv[3],'math')
