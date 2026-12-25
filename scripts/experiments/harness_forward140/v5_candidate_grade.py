"""Keep all students. Evaluate only changed v5 outputs with no exact request cache match."""
from .v5_run import R,V,rows,save,dump,read,sha
from ..dk_teacher128.grade import execute,budget,last,deck
from pathlib import Path
from collections import Counter
import sys,time
out=Path(sys.argv[1]);src=R/sys.argv[3];previous=R/sys.argv[2]
old=V/'score01';path=src/'answers.jsonl'
while not (src/'exit.txt').exists() or not (previous/'exit.txt').exists():time.sleep(10)
assert read(src/'verified.json')['checksum']==sha(path)
assert read(previous/'status.json')['calls'][0]<=290
dump(out/'plan.json',dict(code=sha(Path(__file__)),cap=5,previous=sha(previous/'results.jsonl'),data=sha(path),official='Content'))
def tasks(sc,refs):
    ref={z['_key']:sc._norm_text(z['content']) for z in refs}
    d=read(out/'config.json')
    for src0 in [old,previous]:
        other=read(src0/'config.json')
        assert all(other[k]==d[k] for k in ('commit','sha','helper','gold','model','url','temperature','max_tokens'))
    assert d['model']=='deepseek-v4-flash' and d['url']==deck.GATEWAY
    cache={}
    for j in rows(old/'results.jsonl')+rows(previous/'results.jsonl'):
        r=j['result']
        if not r.get('scores'):continue
        assert j['key']==deck.bind(sc,j['pred'],ref[j['id']])==r['key']
        cache.setdefault(j['key'],r)
    jobs=[];todo={}
    for x in rows(path):
        a=sc._norm_text(x['content']);b=ref[x['id']];k=deck.bind(sc,a,b)
        j=dict(slot=f"candidate_{x['i']:03d}",i=x['i'],id=x['id'],pred=a,gold=b,key=k)
        jobs.append(j)
        if x['source']=='baseline':assert k in cache
        if k and k not in cache:todo.setdefault(k,j)
    assert len(todo)<=2 and len(jobs)==140
    save(out/'jobs.jsonl',jobs)
    yield 'candidate',list(todo.values())
    for k,j in todo.items():cache[k]=last(j,out/'calls')
    save(out/'results.jsonl',[dict(**j,result=cache.get(j['key'],{})) for j in jobs])
execute(out,5,3,tasks)
used=Counter()
for p in (out/'calls').glob('*.json'):
    t=read(p);assert t['model']==deck.MODEL
    used.update({k:v for k,v in t['usage'].items() if isinstance(v,int)})
z=rows(out/'results.jsonl')
dump(out/'status.json',dict(n=len(z),valid=sum(bool(t['result'].get('scores')) for t in z),calls=budget(out/'calls'),usage=used))
