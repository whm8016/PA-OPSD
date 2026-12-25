"""Verify ordered-list boundary changes against immutable response and training texts."""
from collections import Counter
from .v3_input import Path,sys,get,many,write,save,sha,pack
from ..sft_foundation23 import arithmetic
def run(out,bind,sup,pre):
    assert sha(pre)=='37c62f2b523f5f54592fca2d82ea811048840bc4de7352619d0d10a53166ce46'
    assert sha(bind/'panel.jsonl')==get(bind/'status.json')['hashes']['panel.jsonl']
    # Old implementation is byte-for-byte the new one minus the list fix.
    old=pre.read_text(encoding='utf8')
    script=Path(arithmetic.__file__)
    current=script.read_text(encoding='utf8')
    assert old==current[:current.index('    # Detach')]+current[current.index('    t=re.sub(r"[ '):]
    before=vars(arithmetic).copy()
    exec(compile(old[old.index('def screen('):old.index('def main(')],str(pre),'exec'),before)
    data=[(z['arm'],z['i'],z['reply']) for z in many(bind/'panel.jsonl')]
    training=many(sup/'targets.jsonl')
    data.extend(('train_'+a,z['i'],z[a]) for a in ('old','clean') for z in training)
    assert len(data)==1260
    rows=[];fixed=[];tallies={}
    for a,i,r in data:
        u=before['screen'](r);v=arithmetic.screen(r)
        t=tallies.setdefault(a,Counter())
        t.update(dict(n=1,changed=u!=v,old_errors=sum(not e['match'] for e in u),equations=len(v),
                      new_errors=sum(not e['match'] for e in v),has_equation=bool(v)))
        rows.append(dict(arm=a,i=i,original=u,corrected=v))
        if u!=v:fixed.append(dict(arm=a,i=i,reply=r,original=u,corrected=v))
    write(out/'whole.jsonl',rows);write(out/'changes.jsonl',fixed)
    save(out/'status.json',dict(tallies=tallies,inputs={str(k):sha(k) for k in (pre,script,bind/'panel.jsonl',sup/'targets.jsonl',Path(__file__))}))
    print(pack(tallies),[(r['arm'],r['i']) for r in fixed])
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/f for f in sys.argv[2:]))
