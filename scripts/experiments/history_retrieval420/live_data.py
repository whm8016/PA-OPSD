import json,sys,joblib
from pathlib import Path
from .live import prepare,packet,fields,NAMES
from .cardpool import V,D,sha,rows,dump,read,lines

B=D.parent
SRC=B/'gold_evidence_first/inputs_v1'
FOLD=B/'router_content_opd_20261212_r2/packet/folds.json'
PANEL=B/'pedagogical_planning/structure128_20261220_r1/data01/panel.json'
TREE=Path('data/xes3g5m/official/XES3G5M/metadata/questions.json')

def run(out):
    files=[SRC/'sft_memory_first.jsonl',SRC/'dev_prompts.jsonl',FOLD,PANEL,TREE]
    dump(out/'config.json',dict(inputs={str(p):sha(p) for p in files},features=NAMES,
        source={p.name:sha(p) for p in Path(__file__).parent.glob('live*.py')}))
    tr,dev=[list(rows(p)) for p in files[:2]]
    data=packet.data
    assert not any(data.overlaps(tr,dev).values())
    assert len(tr)==420 and len(dev)==140
    folds=read(FOLD)
    assert folds['ids']==[r['sample_id'] for r in tr]
    assert sorted(i for f in folds['folds'] for i in f['held'])==list(range(420))
    for f in folds['folds']:
        assert not any(data.overlaps(*[[tr[i] for i in f[k]] for k in ('fit','held')]).values())
    pilot=read(PANEL)['fit']
    assert len(set(pilot))==128 and set(pilot)<=set(folds['ids'])
    paths={q:[p.split('----') for p in x.get('kc_routes',[]) if p] for q,x in read(TREE).items()}
    dump(out/'paths.json',paths)
    raw=[dict(sample_id=r['sample_id'],messages=r['messages'][:2]) for r in tr+dev]
    lines(out/'public.jsonl',raw)
    lines(out/'dev.jsonl',raw[420:])
    lines(out/'smoke.jsonl',raw[423:424])
    dump(out/'manifest.json',dict(train=folds['ids'],dev=[r['sample_id'] for r in dev],pilot=pilot))
    records=[]
    for i,r in enumerate(raw):
        y=prepare(r,paths)
        assert y['x'].shape[1]==len(NAMES)
        records.append(y)
        if i%100==0:print(i,flush=True)
    joblib.dump(records,out/'features.joblib',compress=1)
    dump(out/'status.json',dict(n=len(records),count=sum(len(r['pool']) for r in records),
          paths=sha(out/'paths.json'),features=sha(out/'features.joblib')))
if __name__=='__main__':run(Path(sys.argv[1]))
