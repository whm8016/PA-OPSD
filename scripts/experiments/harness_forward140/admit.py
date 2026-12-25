"""Confirm loaded adapter, first-answer protocol, and local classification routing."""
from .common import *
from collections import defaultdict
from sklearn.metrics import classification_report,confusion_matrix
import sys
out=Path(sys.argv[1]);tag=sys.argv[2]
ref=rows(CTRL/'generate/responses.jsonl')
proof=read(BASELINE/'source.json')
assert proof['parent']==PIN and sha(CTRL/'generate/responses.jsonl')==proof['responses']
d={}
for port in [21647]:
    fn=ROOT/f'{tag}_{port}/result/responses.jsonl'
    info=read(ROOT/f'watch_{tag}_{port}/verified.json')
    assert info['n']==6 and info['empty']==0 and info['hash']==sha(fn)
    assert info['receipt']['source']==sha(HERE/'readout.py') and info['receipt']['stops']==[151643,151645]
    d[port]=rows(fn)
comp=[]
for a in d[21647]:
    row=dict(id=a['id'],arm=a['arm'],tokens=len(a['tokens']),nonempty=bool(a['content'].strip()))
    if a['arm']=='retain':
        t=ref[a['i']]
        row.update(control=[a['tokens']==t['tokens'] and a['content']==t['content']])
        assert t['id']==a['id'] and a['prompt']==t['prompt']
    comp.append(row)
dump(out/'comparisons.json',comp)
labels=rows(B/'harness_review_20261222_r1/measure01/dev.jsonl')
source=rows(ROOT/'freeze01/local.jsonl')
truth=[r['label'] for r in labels]
names=sorted(set(truth))
mat={}
for k in ['retain','old','new']:
    assert all(r['key']==z['id'] for r,z in zip(labels,source,strict=True))
    pred=[z['arms'][k]['prediction'] for z in source]
    assert set(pred)<=set(names)
    mat[k]=dict(labels=names,matrix=confusion_matrix(truth,pred,labels=names).tolist(),
        scores=classification_report(truth,pred,labels=names,output_dict=True,zero_division=0))
assert mat['old']==mat['new']
dump(out/'diagnosis.json',mat)
print(comp)
print('diagnosis',mat['old']['scores']['macro avg'])
admit=all(z['nonempty'] and all(z.get('control',[True])) for z in comp)
all_rows=[]
for port in PORTS:
    f=ROOT/'freeze01'/f'full{port}.jsonl'
    assert sha(f)==read(ROOT/'freeze01/status.json')['hashes'][f.name]
    all_rows+=rows(f)
all_rows.sort(key=lambda x:x['i'])
assert len(all_rows)==280 and all({x['arm'] for x in all_rows if x['i']==i}=={'old','new'} for i in range(140))
save(out/'paired.jsonl',all_rows)
dump(out/'status.json',dict(paired=sha(out/'paired.jsonl'),device=21647,admitted=admit,tag=tag,code=sha(HERE/'readout.py'),api=0,entry=sha(Path(__file__)),config=sha(ROOT/'freeze01/config.json')))
assert admit
