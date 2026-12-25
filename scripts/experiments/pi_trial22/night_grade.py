"""One bounded Content ledger for all night runs. Reuse identical signed prompts."""
import ctypes
import random
import sys
import time
from .run import O, PIN, read, rows, sha, dump, save
from ..dk_teacher128.grade import execute, last, budget, bind

def main(folder):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    assert budget(O/'score02/calls') == (140, 0)
    cache = {j['key']:j['result'] for j in rows(O/'score02/results.jsonl') if j['result'].get('scores')}
    assert len(cache) == 140
    dev = rows(O/'probe02/dev.jsonl')
    def batches(sc, refs):
        pending = list('CBADEF')
        deadline = time.time() + 10 * 3600
        while pending and time.time() < deadline:
            for arm in pending[:]:
                job = O / ('queue01_'+arm+'_fit')
                if arm not in 'ABC':
                    done = O / 'night01' / (arm+'.done.json')
                    if not done.exists():
                        continue
                    job = O / read(done)['job']
                if not (job/'verified.json').exists():
                    continue
                proof = read(job/'verified.json')
                assert proof['parent']==PIN and proof['dev']==140 and proof['steps']==32
                assert proof['budget']==dict(limit=192,batch=1)
                jobs = bind(arm,sc,refs,job=job,directory=folder,loader=lambda:(None,dev))
                todo = [j for j in jobs if j['key'] not in cache]
                random.Random(42).shuffle(todo)
                yield arm, todo
                results=[]
                for j in jobs:
                    raw = cache.get(j['key']) or last(j,folder/'calls')
                    assert not raw or raw['key']==j['key']
                    results.append(dict(**j,result=raw,reused=j['key'] in cache))
                    if raw.get('scores'):
                        cache[j['key']]=raw
                save(folder/(arm+'.results.jsonl'),results)
                pending.remove(arm)
                dump(folder/'progress.json',dict(pending=pending,requests=budget(folder/'calls')))
            if pending:
                time.sleep(15)
    execute(folder,860,20,batches)
    dump(folder/'status.json',dict(requests=budget(folder/'calls'),completed=[k for k in 'CBADEF' if (folder/(k+'.results.jsonl')).exists()]))

if __name__=='__main__':
    root=O/sys.argv[1]
    try:
        main(root)
    except BaseException:
        dump(root/'status.json',dict(ok=False))
        raise
