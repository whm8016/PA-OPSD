"""Bind all cases to original timeline and test student records."""
from pathlib import Path
import sys,shutil
from ..tutor_transfer.exposure import PRE,elements,hits,exposed
from ..tutor_repair.task import rows,read,write,digest,add,split,facts
from ..tutor_branch.source import truth
S=Path(__file__).parent
OLD=PRE.parent/'tutor_continuation_20261216_r1'
ASSIGN={110:[24,399,336],259:[60,132],126:[146,195,134],165:[288,385],150:[18,254]}
ROUNDS={110:(1,3),259:(2,3),126:(1,3),165:(2,3),150:(1,2)}
def build(o,kind):
    b=o.parent;o.mkdir()
    stage=o.name.removesuffix('_in')
    assert kind in ('probe','trial') and stage.startswith(kind)
    tr=rows(OLD/'cycle01_in/train.jsonl')
    assert len(tr)==68
    data={t['i']:t for t in rows(PRE/'panel01/train.jsonl')}
    dev=rows(PRE/'panel01/dev.jsonl')
    allowed={x['i'] for x in rows(OLD/'screen01/feedback.jsonl')}
    assert set(ASSIGN)<=allowed
    used={t['i'] for t in tr+rows(OLD/'screen01/confirm.jsonl')}
    used|={t['i'] for j in [1,2,3] for t in read(PRE/f'fit01/result/live{j}_examples.json')}
    ids=[i for vals in ASSIGN.values() for i in vals]
    assert not used.intersection(ids) and len(set(ids))==12
    assert len({facts(data[i])[0] for i in ids})==12
    assert len({data[i]['id'].split('||')[0] for i in ids+list(ASSIGN)})==17
    blocked=exposed([x for i in ASSIGN for x in elements(data[i])]+[elements(t)[0] for t in dev])
    for i in ids:
        assert not any(hits(x,blocked) for x in elements(data[i])),i
        facts(data[i])
    bank={};h={}
    for j in [1,2,3]:
        f=OLD/f'cycle0{j}/result/live_train.jsonl'
        assert read(OLD/f'audit_cycle0{j}/passed.json')['passed']
        assert digest(f)==read(f.parent/'done.json')['hashes'][f.name]
        h[str(j)]=digest(f)
        for t,x in zip(tr,rows(f),strict=True):
            assert t['id']==x['id'] and t['prompt']==x['prompt'] and t['prediction']==x['prediction']
            bank[t['i'],j]=x
    for i,(v,w) in ROUNDS.items():
        t=data[i]
        g,bad=bank[i,v],bank[i,w]
        assert g['prompt']==bad['prompt']==t['prompt'] and v<w
        def take(r):
            first=truth(t,r['content']);assert first
            return r['content'][len(first):]
        pos=take(g);neg=take(bad)
        if i==165:pos=pos[pos.index('你可以先算出货车'):]
        assert len(pos)>6 and len(neg)>6 and pos!=neg and pos in g['content'] and neg in bad['content']
        add(o/'source.jsonl',dict(i=i,current=facts(t)[0],problem=split(t)[0].split('知识点')[0].split('\n',1)[1].strip(),positive=pos,negative=neg,
            correct_round=v,error_round=w,student=t['id'],targets=ASSIGN[i]))
        for a in ASSIGN[i]:add(o/'targets.jsonl',dict(data[a],source=i,boundary=a in (336,134)))
    for t in tr[:16]:add(o/'train.jsonl',t)
    for r in rows(o/'source.jsonl'):
        print(r['i'],r['current'],r['positive'][:12],r['negative'][:12])
    receipt=read(OLD/'cycle03/result/live_receipt.json')
    weight=OLD/'weights03/live'
    import hashlib
    with (weight/'adapter_model.safetensors').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['sha']
    manifest=dict(stage=stage,parent=receipt['sha'],config=digest(weight/'adapter_config.json'),origin=h,
        plan=digest(b/'预注册.md'),code={'worker.py':digest(S/'worker.py'),'loss.py':digest(S.parent/'tutor_inheritance/loss.py')},
        builder=digest(__file__),api=0,seed=1216,lr=0,kind=kind)
    if kind=='trial':
        passed=read(b/'audit_probe01/passed.json');assert passed['passed']
        x=read(b/'probe01_in/manifest.json')
        for k in ('plan','code','builder','parent','origin'):assert x[k]==manifest[k]
        for f,v in x['files'].items():assert digest(o/f)==v
        shutil.copyfile(b/'probe01/result/skills.jsonl',o/'skills.jsonl')
        assert digest(o/'skills.jsonl')==passed['sha']
    manifest['files']={f.name:digest(f) for f in o.iterdir()}
    write(o/'manifest.json',manifest)
if __name__=='__main__':build(Path(sys.argv[1]),sys.argv[2])
