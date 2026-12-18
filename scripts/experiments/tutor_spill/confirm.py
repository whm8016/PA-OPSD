"""Independent denominator, math coverage and raw-token checks without a network client."""
from pathlib import Path
import re,sys,json,hashlib,collections
import numpy as np
root=Path('outputs/pa_opsd/tutor_spill_20261216_r1')
def load(p):return json.loads(p.read_text('utf8'))
def lines(p):return [json.loads(x) for x in p.read_text('utf8').splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(out):
    out.mkdir()
    checks={}
    for name in ['short01','full01','measure02','move01','cross01','report02','cal01','loc01','paths01','credit01','column01','first01','view01']:
        p=root/name
        record=load(p/'done.json')
        assert all(sha(p/k)==v for k,v in record['files'].items())
        checks[name]=sha(p/'done.json')
    r=load(root/'report02/summary.json')
    a=np.load(root/'report02/delta.npz')
    for k in ('positive','other','move','cross'):
        dig=[d for d in range(10) if d!=7]
        for which,arr in [('absolute',abs(a[k])),('signed',a[k])]:
            each=[np.mean([z for row in arr[:,d] for z,use in zip(row,a['eligible'][d]) if use]) for d in dig]
            assert abs(float(np.mean(each))-r[k][which]['others']['delta'])<1e-10
    data=lines(root/'view01/records.jsonl')
    assert [z['j'] for z in data]==list(range(1,141))
    assert len(set(x['q'] for x in data))==92
    p=root/'check_full';q=root/'panel02'
    assert all(sha(q/f)==sha(root/'panel01'/f) for f in ('members.jsonl','groups.json','blind.jsonl','summary.json'))
    assert sha(root/'math03/records.jsonl')==sha(root/'math02/records.jsonl')
    assert load(root/'math03/results.json')['paired']==load(root/'math02/results.json')['paired']
    for k,v in load(root/'panel01/lock.json').items():
        f=Path(k)
        assert sha(root/'source01/panel.py' if f.name=='panel.py' else f)==v
    assert load(p/'results.json')['source']==sha(root/'full/verified.json')
    assert all(sha(Path(k))==v for k,v in load(q/'lock.json').items())
    assert load(q/'summary.json')['mismatch']==[]
    raw=lines(q/'members.jsonl')
    checks['offline']=sha(p/'offline/verified.json')
    assert load(p/'offline/verified.json')['api']==0
    blind=lines(q/'blind.jsonl')
    math=lines(root/'math03/records.jsonl')
    verified=load(root/'math03/results.json')
    assert sha(root/'labels01/review.txt')==verified['labels']
    assert len(math)==172
    for k in ['cal','scale','base','live']:
        gen=lines(p/'generated'/(k+'.jsonl'))
        counts=collections.Counter()
        for row,r,m in zip(data,gen,[x for x in raw if x['arm']==k],strict=True):
            text=r['content']
            curr=row['q']
            hist=row['records']
            right={z['id'] for z in hist if z['right']}-{z['id'] for z in hist if not z['right']}
            visible={z['id'] for z in hist}
            refs=[z for z in re.findall(r'\[([0-9]+)\]',text) if z!=curr]
            first=next(iter(refs),None)
            fields=dict(hit=first in right,first_out=bool(first and first not in visible),outside=bool(set(refs)-visible),silent=not refs,safe=bool(refs and set(refs)<=right))
            assert all(row['versions'][k][key]==v for key,v in fields.items())
            assert row['versions'][k]['text']==text and m['q']==curr
            counts.update(fields)
            t=r['tokens']
            repeated=any(all(t[j+length]==t[j] for j in range(i,i+length*2))
                         for length in range(3,33) for i in range(len(t)+1-length*3))
            assert m['repeat']==int(repeated)
            counts.update(dict(repeat=repeated,cap=len(t)==192,empty=not text))
        checks[k]=dict(counts)
        if k not in ('cal','scale'):continue
        z=[x for x in math if x['arm']==k]
        assert len(set(x['j'] for x in z))==86
        for x in z:
            b=next(t for t in blind if t['idx']==x['idx'])
            assert b['j']==x['j'] and b['text']==gen[x['j']-1]['content']
        for field,pred in [('error',lambda t:t.startswith('E')),('useful',lambda t:t=='P'),('direct',lambda t:t.endswith('D')),('unknown',lambda t:t.startswith('U'))]:
            assert sum(pred(x['tag']) for x in z)==verified['groups'][k][field]
    checks['code']=sha(Path(__file__))
    checks['math']=sha(root/'math03/results.json')
    (out/'verified.json').write_text(json.dumps(checks,indent=1))
    print('verified',checks['cal'],checks['scale'])
if __name__=='__main__':run(root/sys.argv[1])
