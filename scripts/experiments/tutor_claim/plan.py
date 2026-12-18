from .build import *
import shutil
def run(o,kind):
    b=o.parent;o.mkdir()
    src=b/'bank03';r=read(src/'receipt.json')
    assert r['src']==digest(S/'build.py')
    for k,h in r['hashes'].items():
        assert digest(src/k)==h
        if k in ('train.jsonl','dev.jsonl','replay.jsonl'):shutil.copyfile(src/k,o/k)
    assert kind in ('short','fit') and o.name.startswith(kind)
    w=PRE/'weights01/live3/adapter_model.safetensors'
    assert digest(w)==read(LAST/'trial01/result/config.json')['parent']
    m=dict(stage=o.name.removesuffix('_in'),kind=kind,lr=1.e-5,seed=1216,parent=digest(w),plan=digest(b/'预注册.md'),
          files={f.name:digest(f) for f in o.iterdir()},code={k:digest(S/k) for k in ('worker.py','loss.py')},
          arms=['live'] if kind=='short' else ['live','static','pool','ce'],rounds=1 if kind=='short' else 3,api=0)
    if kind=='fit':
        for k in ('code','files','plan','lr','seed','parent'):assert m[k]==read(b/'short03_in/manifest.json')[k]
        assert read(b/'audit_short03/passed.json')['passed'] and read(b/'check_short03/passed.json')['passed']
    write(o/'manifest.json',m);print(m['stage'],m['parent'],m['plan'])
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
