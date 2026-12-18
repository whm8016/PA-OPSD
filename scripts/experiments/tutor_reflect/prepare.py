from .panel import *
def data(b):
    d=b/'panel03'
    for f,h in read(d/'receipt.json')['files'].items():assert digest(d/f)==h
    assert read(d/'skill.json')==skill(b)
    out={k:rows(d/(k+'.jsonl')) for k in ['gate','fit','reserve']}
    assert list(map(len,out.values()))==[16,24,12]
    assert len({x['id'].split('||')[0] for vs in out.values() for x in vs})==52
    seen=exposed([e for u in source() for e in u['context']])
    raw={t['i']:t for t in pool()}
    for k,vs in out.items():
        assert all(t==raw[t['i']] and not any(hits(e,seen) for e in elements(t)) for t in vs)
        if k!='fit':
            assert len(set(facts(t)[0] for t in vs))==len(vs)
            assert not {t['i'] for t in vs}&{t['i'] for g in cohort() for t in g}
        more=exposed([e for t in vs for e in elements(t)])
        seen=tuple(x|y for x,y in zip(seen,more))
    return out

def make(o):
    b=o.parent;d=data(b)
    if o.name=='fit01_in':
        arms={k:d[k] for k in ['gate','fit']}
        replay=rows(PV/'fit01_in/replay.jsonl')
        assert digest(PV/'fit01_in/replay.jsonl')==read(PV/'fit01_in/manifest.json')['files']['replay.jsonl']
        bs=12
    else:
        from .propose import conditions
        arms=conditions(b)
        replay=[dict(**t,expected=x['tokens']) for t,x in zip(d['gate'],rows(b/'fit01/result/gate.jsonl'),strict=True)]
        bs=8
    o.mkdir()
    for name,ts in dict(replay=replay,**arms).items():
        for t in ts:
            assert len(t['prompt'])+192<=4096
            add(o/(name+'.jsonl'),t)
    write(o/'manifest.json',dict(files={f.name:digest(f) for f in o.iterdir()},code={'worker.py':digest(HERE/'worker.py')},plan=digest(b/'准入.md'),
        parent=digest(START),seed=1216,lr=0,api=0,steps=0,stage=o.name.removesuffix('_in'),arms=list(arms),bs=8,replay_bs=bs,limit=192))
if __name__=='__main__':make(Path(sys.argv[1]))
