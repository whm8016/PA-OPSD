"""Resume the pinned IC entry, limiting thread count and request rate after a 429."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import sys
import time
from . import ic


def main(out, workers, pace):
    assert 1 <= workers <= 4 and 2.5 <= pace <= 30
    claims=list(out.parent.glob('call*/*.claim'))
    assert claims and len(claims) < ic.LIMIT
    assert all((p.parent/'exit.txt').read_text().strip()=='0' for p in claims)
    failures=list(out.parent.glob('call*/*.error'))
    throttled=[p.stat().st_mtime for p in failures if ic.read(p).get('code')==429]
    assert all(ic.read(p).get('code') not in (400,401,403,404) for p in failures)
    ic.dump(out/'pace.json',dict(max_workers=workers,min_interval=pace,previous_attempts=len(claims),
        previous_throttles=len(throttled),code=ic.sha(Path(__file__)),scorer=ic.sha(Path(ic.ic.__file__))))
    if throttled:
        time.sleep(max(0.,max(throttled)+65-time.time()))
    gate=threading.Lock()
    stopped=threading.Event()
    next_at=0.

    class PacedPool(ThreadPoolExecutor):
        def __init__(self,n):
            super().__init__(min(workers,n))

        def map(self,fn,*iterables,**kwargs):
            def paced(*args):
                nonlocal next_at
                with gate:
                    if stopped.wait(max(0.,next_at-time.monotonic())):
                        return
                    next_at=time.monotonic()+pace
                value=fn(*args)
                error=out/(args[0]['uid']+'.error')
                if error.exists() and ic.read(error).get('code') in (400,401,403,404,429):
                    stopped.set()
                return value
            return super().map(paced,*iterables,**kwargs)

    # Reuse the existing claim ledger, request options, provider, parser and stop rules.
    old=ic.ic.ThreadPoolExecutor
    try:
        ic.ic.ThreadPoolExecutor=PacedPool
        ic.call(out)
    finally:
        ic.ic.ThreadPoolExecutor=old


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]))
