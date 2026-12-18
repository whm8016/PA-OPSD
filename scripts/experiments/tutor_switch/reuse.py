"""Bind frozen forward cache to exact rebuilt input bytes, including new prompt checks."""
import sys,shutil
from pathlib import Path
from .fit import ROOT,dump,digest,load

def run(out):
    out.mkdir();root=out.parent
    ref=ROOT/'tutor_switch_20261216_r1'
    for d in (root,ref):
        assert all(digest(Path(k))==v for k,v in load(d/'input01/lock.json').items())
    report={}
    for f in (ref/'input01').glob('*.jsonl'):
        report[f.name]=digest(f)
        assert digest(root/'input01'/f.name)==report[f.name]
    for name in ['probe01','encode01']:
        src=ref/name
        meta=load(src/'config.json')
        assert meta['input']==digest(ref/'input01/lock.json') and meta['entry']==digest(Path(__file__).with_name('encode.py'))
        assert all(v==digest(src/k) for k,v in load(src/'done.json')['hashes'].items())
        shutil.copytree(src,root/name)
        report[name]=digest(src/'done.json')
    dump(out/'verified.json',report)
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
