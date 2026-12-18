from ..tutor_transition.evaluate import *
from ..tutor_claim.audit import verify_output
ROOT=PRE.parent/'tutor_transition_20261217_r1'
HERE=Path(__file__).parent
MODES=['plain','generic','first','ordered','unordered','plan_id','cold_id','hot_id']
GEN=MODES[:4]
NETS=['parent','fixed','live']
def build(o):
    o.mkdir();b=o.parent;tok=Tokenizer.from_file(str(TOK))
    enc=lambda t:tok.encode(t,add_special_tokens=False).ids
    subjects={k:enc(k)[0] for k in ['你','我们','1','x']}
    assert all(enc(k)==[v] for k,v in subjects.items())
    src=ROOT/'fit01_in';m=read(src/'manifest.json')
    base=ROOT/'fit01/result';frozen=read(base/'done.json')
    for d,files in [(src,m['files']),(base,frozen['hashes'])]:
        for fn,h in files.items():assert digest(d/fn)==h
    assert read(ROOT/'audit_fit01/passed.json')['passed']
    panel0=panel();assert panel0==rows(src/'plain.jsonl')
    for k in MODES:shutil.copyfile(src/(k+'.jsonl'),o/(k+'.jsonl'))
    shutil.copyfile(src/'replay.jsonl',o/'replay.jsonl')
    bank=rows(A/'bank02/train.jsonl')
    assert digest(A/'bank02/train.jsonl')==read(A/'bank02/receipt.json')['files']['train.jsonl']
    assert len(set(t['id'].split('||')[0] for t in bank+panel0))==48
    exposed24=exposed([e for t in bank for e in elements(t)])
    marks=[];extra={}
    for j,(t,x) in enumerate(zip(panel0,rows(base/'plain.jsonl'),strict=True)):
        verify_output(t,x,tok,192)
        txt=re.match('^.+?。(那道题(?:里，?)?|当时)?',x['content']).group()
        prefix=enc(txt);assert prefix==x['tokens'][:len(prefix)] and status(t,txt)
        word=x['tokens'][len(prefix)];on=word in [subjects['你'],subjects['我们']]
        rec=dict(i=t['i'],q=facts(t)[0],id=t['id'],at_risk=on,prefix=prefix,text=txt,observed=word,
             clean=not any(hits(e,exposed24) for e in elements(t)))
        add(o/'anchors.jsonl',rec);marks.append(rec)
        if t['i']==108:
            v=rows(o/'hot_id.jsonl')[j];y=rows(base/'hot_id.jsonl')[j]
            verify_output(v,y,tok,192)
            assert 'x/10' in v['public'][0]['content'] and '错误减数就是10x' in y['content']
            p=y['content'].split('10x')[0]
            assert p.endswith('错误减数就是') and enc(p+'10x')==y['tokens'][:len(enc(p+'10x'))]
            assert enc(p+'x/10')==enc(p)+enc('x/10')
            extra=dict(row=j,i=t['i'],source='hot_id',prefix=enc(p),text=p,actual=y['tokens'],correct=enc('x/10'),wrong=enc('10x'),public_original=x['content'])
    assert len(marks)==24 and sum(r['at_risk'] for r in marks)==15 and sum(r['clean'] for r in marks)==16 and extra
    write(o/'math.json',extra)
    hashes={'parent':m['parent']}
    for k in NETS[1:]:
        h=digest(A/'weights/pull03'/k/'adapter_model.safetensors')
        assert h==read(A/'audit_cycle03/ok.json')['receipts'][k]['sha']
        hashes[k]=h
    write(o/'manifest.json',dict(stage=o.name.removesuffix('_in'),seed=1216,parent=hashes['parent'],sha=hashes,
        modes=MODES,generate=GEN,models=NETS,source=digest(src/'manifest.json'),results=digest(base/'done.json'),
        code={'worker.py':digest(HERE/'worker.py')},files={f.name:digest(f) for f in o.iterdir()},
        plan=digest(b/'预注册.md'),limit=192,batch=12,subjects=subjects,steps=0,api=0))
    print('heldout',sum(r['at_risk'] and r['clean'] for r in marks),'math char',extra['text'][-20:])
if __name__=='__main__':build(Path(sys.argv[1]))
