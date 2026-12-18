"""Independent text/grade joins and all sign flips on every possible missing mean."""
from pathlib import Path
import sys, json,hashlib,itertools,re
import numpy as np
from fractions import Fraction
from math import comb
BASE=Path('outputs/pa_opsd/math_within_20261217_r1')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return [json.loads(x) for x in p.read_text('utf8').splitlines()]
def load(p):return json.loads(p.read_text('utf8'))
def verified(d):
    m=load(d/'done.json')
    for k,v in m['hashes'].items():assert sha(d/k)==v
    return m
def test(values):
    n=len(values)
    hit=sum(v>0 for v in values)
    loss=sum(v<0 for v in values)
    p=min(1,2*sum(comb(hit+loss,i) for i in range(min(hit,loss)+1))/2**(hit+loss))
    total=abs(sum(values))
    flip=sum(abs(sum(a*b for a,b in zip(s,values)))>=total for s in itertools.product((-1,1),repeat=n))/2**n
    return dict(win=hit,loss=loss,tie=n-hit-loss,sign=p,flip=flip,mean=float(sum(values)/n))
def run(out):
    out.mkdir()
    d=BASE/'score01';p=BASE/'pack01'
    assert verified(d)['source']==sha(BASE/'labels01/done.json')
    assert verified(BASE/'labels01')['source']==sha(p/'done.json')
    assert verified(p)['plan']==sha(BASE/'预案.md')
    raw=read(p/'drafts.jsonl')
    scores=read(d/'rows.jsonl')
    sources=load(BASE.parent/'citation_value_20261216_r1/pack01/done.json')['sources']
    table={}
    for name,meta in sources.items():
        f=Path(meta['file'])
        assert sha(f)==meta['sha'] and meta['batch']==4
        table[name]=read(f)
    manifest=read(BASE.parent/'time_binding_20261216_r1/full_panel01/dev.jsonl')
    excluded=set(load(p/'done.json')['excluded'])
    seen=set()
    for x,y in zip(raw,scores,strict=True):
        i=y['number']-1
        assert x['label']==y['label'] and y['q'] not in excluded
        assert y['digest']==hashlib.sha256(x['text'].encode()).hexdigest()
        assert (y['id'],y['digest']) not in seen
        seen.add((y['id'],y['digest']))
        sample=manifest[i]
        assert sample['id']==y['id'] and x['question'] in sample['public'][1]['content']
        card=json.loads(sample['public'][1]['content'].split('学情记录\n')[1].split('\n预测诊断')[0])
        cites=[a for a in re.findall(r'\[(\d+)\]',x['text']) if a!=y['q']]
        assert cites==y['refs'] and cites
        for k in cites:
            prev=[z for z in card['可引用历史'] if z.startswith('['+k+']')]
            assert prev and all(z.strip().endswith('结果: 正确') for z in prev)
            assert all(z.split('时间: ')[1].splitlines()[0]<x['question'].split('时间: ')[1].splitlines()[0] for z in prev)
        for source in y['sources']:
            z=table[source][i]
            assert z['content']==x['text'] and z['prompt']==sample['prompt'] and z['prediction']==sample['prediction']
            assert len(z['tokens'])==y['n']<=192
    cases=read(d/'pairs.jsonl')
    assert len(cases)==len({t['q'] for t in cases})==9
    possibilities=[]
    for t in cases:
        z=[v for v in scores if t['q']==v['q'] and v['code'] in 'PE']
        assert len({(r['id'],tuple(r['refs'])) for r in z})==1
        values=[]
        for r in z:
            v=r['score']
            values.append([Fraction(sum(v[k+'_score'] for k in ['history','strategy','coherence','comprehension']),4)] if v else [Fraction(j,4) for j in range(4,21)])
        def delta(u):
            def mean(c):
                g=[x for x,y in zip(u,z) if y['code']==c]
                return sum(g)/len(g)
            return mean('P')-mean('E')
        options=list(map(delta,itertools.product(*values)))
        assert [float(min(options)),float(max(options))]==[a[4] for a in t['diff']]
        possibilities.append(options)
    answers=[test(v) for v in itertools.product(*possibilities)]
    stats=load(d/'results.json')['all']
    fields={k:[min(a[k] for a in answers),max(a[k] for a in answers)] for k in answers[0]}
    assert len(answers)==17 and np.allclose(fields['mean'],np.array(stats['avg'])[:,4])
    print(fields)
    (out/'check.json').write_text(json.dumps(dict(n=len(scores),api=0,source=sha(d/'done.json'),code=sha(Path(__file__)),
        range=fields,possible=answers),indent=2),'utf8')
if __name__=='__main__':run(BASE/sys.argv[1])
