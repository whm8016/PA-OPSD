"""Unmodified official Content calls. Reuse only equal request keys and judge configurations."""
from .v5_run import R,V,read,rows,sha,save,dump
from ..dk_teacher128.grade import execute,budget,last,deck
from pathlib import Path
from collections import Counter
import sys,time
out=Path(sys.argv[1]);s=R/'stream01';original=V/'score01'
cap=275
dump(out/'plan.json',dict(code=sha(Path(__file__)),cap=cap,reference=sha(original/'results.jsonl'),stream=str(s),official='Content',extra=20))
cache={}
def batches(sc,refs):
    gold={r['_key']:sc._norm_text(r['content']) for r in refs}
    old=read(original/'config.json');cfg=read(out/'config.json')
    keys=['commit','sha','helper','gold','model','url','temperature','max_tokens']
    assert all(cfg[k]==old[k] for k in keys) and cfg['model']=='deepseek-v4-flash' and cfg['url']==deck.GATEWAY
    for z in rows(original/'results.jsonl'):
        assert z['key']==deck.bind(sc,z['pred'],gold[z['id']])==z['result']['key']
        assert z['result']['scores']
        cache[z['key']]=z['result']
    assert len(gold)==140
    stream=[]
    for end in range(10,141,10):
        ready=s/f'ready{end}.json'
        while not ready.exists():
            if (s/'exit.txt').exists():raise RuntimeError('stream interrupted')
            time.sleep(7)
        p=s/f'block{end}.jsonl'
        assert sha(p)==read(ready)['sha']
        jobs=[];todo={}
        for row in rows(p):
            pred=sc._norm_text(row['content']);g=gold[row['id']]
            k=deck.bind(sc,pred,g)
            j=dict(i=row['i'],arm=row['arm'],slot=f"{row['arm']}_{row['i']:03d}",id=row['id'],key=k,pred=pred,gold=g)
            if row['arm']=='full':assert k in cache
            if k and k not in cache:todo.setdefault(k,j)
            jobs.append(j)
        save(out/f'jobs{end}.jsonl',jobs)
        yield str(end),list(todo.values())
        for k,j in todo.items():
            result=last(j,out/'calls')
            if result:assert k==result['key']
            cache[k]=result
        items=[dict(**j,result=cache.get(j['key'],{})) for j in jobs]
        stream.extend(items);save(out/f'group{end}.jsonl',items)
    save(out/'results.jsonl',stream)
execute(out,cap,20,batches)
used=Counter()
for p in (out/'calls').glob('*.json'):
    t=read(p);assert t['model']==deck.MODEL
    used.update({k:v for k,v in (t['usage'] or {}).items() if isinstance(v,int)})
results=rows(out/'results.jsonl')
dump(out/'status.json',dict(n=len(results),valid=sum(bool(x['result'].get('scores')) for x in results),calls=budget(out/'calls'),usage=used))
