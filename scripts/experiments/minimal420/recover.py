"""Use only confirmed unused Content retry capacity, once per still missing transcript."""
from .score import *
from ..dk_teacher128 import hidden
from ..clean420 import dump
import msvcrt
def unresolved(sc):
    result=[]
    for j in jobs('v1',sc):
        attempts=[read(p) for p in (D/'v1/calls').glob(j['slot']+'.*.score')]
        assert attempts and all(a['key']==j['key'] for a in attempts)
        if not any(a['scores'] for a in attempts):result.append(j)
    return result
def main():
    assert __debug__ and read(FIXED/'account.json')['calls']==656
    for arm in ('v1','v2'):
        assert list((D/arm).glob('*/exit.json'))
    c1,c2=[grade.budget(D/a/'calls')[0] for a in ('v1','v2')]
    assert c1<=136 and c2==128
    if len(sys.argv)==1:
        result=unresolved(deck.source()[0])
        if not result:return
        f=D/'recovery';f.mkdir()
        with (f/'run.log').open('xb') as log:
            p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u','-m',__package__+'.recover','worker'],env=dict(os.environ,PYTHONHASHSEED='0'),
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        dump(f/'launch.json',dict(pid=p.pid,at=time.time(),entries=len(result)))
        print(p.pid,len(result));return
    hidden();f=D/'recovery'
    lock=(f/'budget.lock').open('a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    assert not (f/'calls').exists()
    data=unresolved(deck.source()[0])
    cap=min(8,len(data))
    assert 0<cap and c1+c2+cap+72<=344
    # Attempt the least-tried items first. Every student, including failures, remains in the denominator.
    data.sort(key=lambda j:len(list((D/'v1/calls').glob(j['slot']+'.*.claim'))))
    lines(f/'panel.jsonl',data[:cap])
    def tasks(sc,_):
        assert all(j in unresolved(sc) for j in data[:cap])
        yield 'v1',data[:cap]
    grade.execute(f,cap,0,tasks)
    dump(f/'exit.json',dict(at=time.time(),budget=grade.budget(f/'calls'),cap=cap))
if __name__=='__main__':main()
