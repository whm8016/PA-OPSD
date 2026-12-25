"""Run named jobs in sequence after an existing deployment is verified."""
from . import R,read,sha,hidden,transport,UUID
import sys,time,re
from .run import launch
def wait(name):
    assert re.fullmatch('[a-z_]+[0-9]+',name)
    from . import O
    d=(O/'education21_20261220_r1' if name.startswith('probe') else R)/name
    assert d.is_dir() and read(d/'device.json')['uuid']==UUID
    stop=time.monotonic()+8600
    while not (d/'verified.json').exists():
        assert time.monotonic()<stop
        if (d/'returned.json').exists():
            assert read(d/'returned.json')['exit']==0
        time.sleep(8)
    ok=read(d/'verified.json')
    if name.startswith('probe'):
        assert ok['ok'] and ok['n']==128 and ok['raw']==sha(d/'result/first.jsonl')
    else:
        assert ok['sha']==sha(d/'result/responses.jsonl')
if __name__=='__main__':
    hidden()
    for arg in sys.argv[1:]:
        print(arg,flush=True)
        if arg.startswith('after='):wait(arg[6:])
        elif arg.startswith('edu'):
            from ..education21.probe import package,verify
            from . import O
            root=O/'education21_20261220_r1'
            tag=arg[3:];sm=tag.startswith('smoke')
            assert re.fullmatch('(smoke|probe)[0-9]+',tag)
            remote,batch=transport()
            previous=remote.allowed_root
            remote.allowed_root=lambda where,old=previous: old(where) or where.resolve()==root.resolve()
            target=root/tag
            if not target.exists():package(target,sm)
            batch.run_job(root,tag,7200)
            verify(target)
            assert read(target/'verified.json')['ok']
        elif arg=='rename':
            import subprocess
            subprocess.run([sys.executable,'-B','-u','-X','utf8','-m','scripts.experiments.paper21.rename','renamesmoke01','renamedev01'],
                check=True,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        else:launch(arg)
