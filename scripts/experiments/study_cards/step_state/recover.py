"""Rehydrate the exact completed archive in a fresh local folder, no new training."""
from pathlib import Path
import shutil,tarfile,re
from .io import sha,read,write,rows
from . import ROOT
def run(out,name):
    original=ROOT/name
    cfg=read(original/'status.json')
    assert cfg['status']=='failed' and 'No space left' in (original/'run.log').read_text('utf8')
    assert all(sha(original/k)==v for k,v in cfg['files'].items())
    assert (original/'remote.exitcode').read_text().strip()=='0'
    last=rows(original/'polls.jsonl')[-1]['reply']
    signature=re.search(r'([0-9a-f]{64})  return.tar',last)[1]
    assert 'EXIT=0' in last and sha(original/'return.tar')==signature
    for n in ['samples.jsonl','discovery.jsonl','launched.json','remote.run.log','return.tar','remote.exitcode','polls.jsonl']:
        shutil.copyfile(original/n,out/n)
        assert sha(original/n)==sha(out/n)
    shutil.copytree(original/'payload',out/'payload')
    with tarfile.open(out/'return.tar','r:') as tar:
        assert all((m.name in ('result','result.sha','code.txt') or m.name.startswith('result/'))
                   and (m.isfile() or m.isdir()) and '..' not in m.name and chr(92) not in m.name for m in tar)
        tar.extractall(out,filter='data')
    expected={n:h for h,n in (x.split() for x in (out/'result.sha').read_text('utf8').splitlines())}
    assert expected=={f.relative_to(out).as_posix():sha(f) for f in (out/'result').rglob('*') if f.is_file()}
    assert (out/'code.txt').read_text().strip()=='0'
    write(out/'returned.json',dict(source=read(out/'launched.json')['remote'],archive=signature,files=expected,exit=0,
             recovered=name,original=sha(original/'status.json')))
    print('archive verified',name,len(expected),signature)
