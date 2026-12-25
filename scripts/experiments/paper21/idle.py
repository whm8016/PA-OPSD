"""Verify local artifacts and live GPU/queue state before the existing desktop reminder."""
from . import hidden,PORT,UUID,R,O,read,sha,transport,dump
from ..tutor_loss20 import idle as original
from . import SRC
import sys,time
def close(tag):
    remote,batch=transport()
    d=R/tag;d.mkdir()
    remote.bind(R)
    original.bind=remote.bind
    checks=[]
    for root in [R,O/'education21_20261220_r1']:
        for p in sorted(root.glob('*/launched.json')):
            j=p.parent
            meta=read(j/'device.json')
            if meta['port']!=PORT:continue
            assert meta['uuid']==UUID and UUID in read(p)['command']
            ret=read(j/'returned.json')
            assert ret['exit']==0 and sha(j/'return.tar')==ret['archive']
            assert all(sha(j/k)==v for k,v in ret['files'].items())
            assert read(j/'verified.json').get('ok',True)
            checks.append(dict(job=str(j),hash=sha(j/'verified.json'),archive=ret['archive'],command=read(p)['command']))
    assert checks
    dump(d/'artifacts.json',checks)
    for name in ('first','second'):
        v=original.snapshot()
        dump(d/(name+'.json'),v)
        assert v['idle']
        time.sleep(1)
    dump(d/'verified.json',dict(at=remote.now(),port=PORT,uuid=UUID,idle=True,returned=len(checks),released=False))
    print('verified',PORT,len(checks),flush=True)
    original.notify(d)
if __name__=='__main__':
    hidden();close(sys.argv[1])
