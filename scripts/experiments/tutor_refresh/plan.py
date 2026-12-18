"""Freeze the transfer set and training evidence before the run."""
from ..tutor_claim.build import *
from ..tutor_claim.audit import verify_output
import shutil
S2=Path(__file__).parent
A=PRE.parent/'tutor_claim_20261217_r1'
REF=A/'fit02/result'
def extra_items(ts,ds):
    source=exposed([e for t in ts for e in elements(t)])
    used={v['i'] for k in [1,2,3] for v in read(PRE/f'fit01/result/live{k}_examples.json')}
    fit=exposed([e for t in rows(PRE/'panel01/train.jsonl') if t['i'] in used for e in elements(t)])
    extra=[]
    for t in rows(PRE/'panel01/dev.jsonl'):
        if any(hits(e,source) or 'image_' in e for e in elements(t)) or not (facts(t)[1]|facts(t)[2]):continue
        x=elements(t)[0]
        if hits(x,exposed([elements(z)[0] for z in ds+extra])) or hits(x,fit):continue
        extra.append(t)
    assert len(extra)==15 and len(set(t['id'].split('||')[0] for t in ts+ds+extra))==47
    return extra
def run(o,kind):
    b=o.parent;o.mkdir()
    m=read(A/'fit02_in/manifest.json')
    assert read(A/'audit_fit02/passed.json')['passed'] and read(A/'recheck01/result.json')['shadow']
    assert m['code']=={k:digest(S/k) for k in ('worker.py','loss.py')}
    for f,h in m['files'].items():
        assert digest(A/'bank03'/f)==h
        shutil.copyfile(A/'bank03'/f,o/f)
    ts,ds=[rows(o/k) for k in ('train.jsonl','dev.jsonl')]
    for t in extra_items(ts,ds):add(o/'extra.jsonl',t)
    for i in (1,2):
        name='base_round1.jsonl' if i==1 else 'static_round2.jsonl'
        assert digest(REF/name)==read(REF/'done.json')['hashes'][name]
        for t,x in zip(ts,rows(REF/name),strict=True):verify_output(t,x,Tokenizer.from_file(str(TOK)),80)
        shutil.copyfile(REF/name,o/name)
    assert kind in ('short','fit') and o.name.startswith(kind)
    shutil.copyfile(b/'review2.json',o/'review2.json')
    refs={tag:digest(A/'weights04'/tag/'adapter_model.safetensors') for tag in ['static','pool','live','ce']}
    assert all(v==read(REF/(k+'_receipt.json'))['sha'] for k,v in refs.items())
    m.update(stage=o.name.removesuffix('_in'),kind=kind,plan=digest(b/'预注册.md'),refs=refs,
             files={f.name:digest(f) for f in o.iterdir()},code={'core.py':digest(S/'worker.py'),'loss.py':digest(S/'loss.py'),'worker.py':digest(S2/'worker.py')},
             fork=read(REF/'fork.json'),arms=['refresh'] if kind=='short' else ['refresh','once'],rounds=1 if kind=='short' else 3)
    if kind=='fit':
        short=read(b/'short01_in/manifest.json')
        for k in ('code','files','plan','lr','seed','parent','refs','fork'):assert m[k]==short[k]
        assert read(b/'audit_short01/passed.json')['passed'] and read(b/'check_short01/passed.json')['passed']
    write(o/'manifest.json',m)
    print(m['stage'],m['plan'],[x['i'] for x in rows(o/'extra.jsonl')])
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
