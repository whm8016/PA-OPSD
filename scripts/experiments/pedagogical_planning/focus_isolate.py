"""Offline integration and regression run in an isolated interpreter."""
from .common import *
from .events import key,bank
from . import fresh
import subprocess
def run(out,checked,readout):
    check=load(pin(checked,root=NEW));package=check['stage']
    info=load(pin(package,root=NEW));base=NEW/package/'delivery'
    assert sha(base/'manifest.json')==info['sha']==check['manifest']
    assert all(sha(base/k)==h for k,h in info['files'].items())
    assert info['release']==fresh.DIGEST
    state=load(pin(info['source'],root=NEW))['source']
    people=[x for x in rows(pin(state,'samples.jsonl',NEW)) if x['split'] in ('train','dev') and x['covered']]
    assert Counter(t['split'] for t in people)=={'train':73,'dev':19}
    originals=rows(pin(checked,'samples.jsonl',NEW))
    assert [t['u'] for t in originals]==[t['u'] for t in people]
    cases=[dict(args=[*key(t),bank()[t['q']]['body']],**r) for r,t in zip(originals,people,strict=True)]
    requested={str(r['u']):[] for r in cases}
    for t in rows(pin(readout,'samples.jsonl',NEW)):
        requested[str(t['u'])].append(t['out']['action'])
    for t in rows(pin(readout,'examples.jsonl',NEW)):
        requested[str(t['u'])].extend(x['action'] for x in t['portable'].values())
    book=rows(pin(info['stage'],'samples.jsonl',NEW))
    tasks=dict(cases=cases,requested=requested,book=book)
    cmd=[sys.executable,'-I','-S','-B','-X','utf8',str(out/'code/focus_isolated.py'),str(base),str(fresh.HOME)]
    p=subprocess.run(cmd,input=json.dumps(tasks,ensure_ascii=False).encode(),capture_output=True,timeout=800,cwd=out,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if p.returncode:raise RuntimeError(p.stderr.decode('utf8')[-1400:])
    data=json.loads(p.stdout)
    counts=data['counts'];print(counts)
    assert counts['reviewed']==52 and counts['unreviewed']==40
    assert counts['combinations']==52*4*324
    assert counts['body_changed']==52*4*12*12
    assert counts['invalid']==52*4*7 and counts['rejected'] and counts['fact']
    assert all(f'{u}_{p}' in data['examples'] for u,plans in requested.items() for p in plans)
    dump(out/'samples.jsonl',data['people'])
    write(out/'outputs.json',data['examples'])
    write(out/'verified.json',dict(package=package,readout=readout,counts=counts,release=info['release'],
        manifest=info['sha'],flags=cmd[1:6],api=0,updates=0))
