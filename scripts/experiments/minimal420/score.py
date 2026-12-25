"""Score the fixed training panel only. Explicit ledger per arm, no model updates."""
from . import *
from ..dk_teacher128 import grade,hidden
import subprocess,sys,time,os
from ..opd_evolution_research import content_deck as deck

def panel(arm):
    assert arm in ('v1','v2')
    t=FIXED/'candidate.jsonl' if arm=='v1' else D/'freeze01/panel.jsonl'
    if arm=='v2': assert sha(t)==read(t.parent/'config.json')['panel']
    vals={r['id']:r for r in rows(t)}
    orig={r['id']:r for r in S}
    for k in FIT:
        x=vals[k]; y=orig[k]
        assert x==dict(y,content=x['content']) and x['content'].strip()
        yield k,x['content'],y['content']

def jobs(arm,sc):
    for i,(key,c,g) in enumerate(panel(arm),1):
        pred,gold=map(sc._norm_text,(c,g))
        yield dict(id=key,arm=arm,slot=f'{arm}_{i:03}',pred=pred,gold=gold,key=deck.bind(sc,pred,gold))

def run(arm,folder):
    hidden()
    assert read(FIXED/'account.json')['calls']==656 and 656+2*136+72<=1000
    if arm=='ic':
        from .ic import run_ic
        return run_ic(folder)
    assert arm in ('v1','v2')
    def batches(sc,refs):
        data=list(jobs(arm,sc))
        assert len(data)==128
        lines(folder/'panel.jsonl',data)
        yield arm,data
    # Separate local worker count, keeping the pinned provider, spacing and judge.
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch
    with patch.object(grade,'ThreadPoolExecutor',lambda _: ThreadPoolExecutor(12 if arm=='v2' else 5)):
        grade.execute(D/arm,136,8,batches)
    dump(folder/'exit.json',dict(at=time.time(),claims=grade.budget(D/arm/'calls')))

def launch(arm):
    assert arm in ('v1','v2','ic')
    f=D/arm/str(time.time_ns())
    f.mkdir(parents=True)
    with (f/'run.log').open('xb') as log:
        p=subprocess.Popen([sys.executable,'-B','-u','-X','utf8','-m',__package__+'.score',arm,str(f)],
                     env=dict(os.environ,PYTHONHASHSEED='0'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    dump(f/'launch.json',dict(pid=p.pid,arm=arm,start=time.time(),code=sha(Path(__file__))))
    print(f,p.pid)
if __name__=='__main__':
    if len(sys.argv)==2:launch(sys.argv[1])
    else:run(sys.argv[1],Path(sys.argv[2]))
