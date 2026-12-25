"""Score returned A/B arms during C/D training. Same locked ledger and upstream."""
from .grade import *
from .jobs import check
from .watch import await_run
import psutil,os
hidden()
tag,pid,label=sys.argv[1:]
out=R/label;out.mkdir()
dump(out/'started.json',dict(pid=os.getpid(),time=time.time(),method='interleave A and B using same four-arm ledger, seed 42'))
assert len(list(R.glob('blind*/calls/*.claim')))<=180
s,f=paths(tag)
await_run(f['B'].name,pid)
for a in 'AB':
 proof=check(f[a])
 assert not proof['short'] and proof['step1']==check(s[a])['step1']
 assert rows(s[a]/'result/rollouts.jsonl')==rows(f[a]/'result/rollouts.jsonl')[:4]
dev=rows(R/'panel01/dev.jsonl')
def batches(sc,refs):
 assert [x['id'] for x in dev]==[x['_key'] for x in refs]
 arms={a:bind(a,sc,refs,job=f[a],directory=D,loader=lambda:(None,dev)) for a in 'AB'}
 unique={}
 for i,x in enumerate(dev):
  for a in 'AB':
   j=arms[a][i]
   unique.setdefault((x['id'],j['key']),j)
 seq=list(unique.values())
 random.Random(42).shuffle(seq)
 lines(out/'order.jsonl',seq)
 return [('early_ab',seq)]
execute(D,820,260,batches)
dump(out/'done.json',dict(calls=budget(ledger),time=time.time()))
