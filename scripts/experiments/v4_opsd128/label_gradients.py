"""Link literal target forms to the observed per-position CE gradient of each formal run."""
from collections import Counter
import csv
import math
from pathlib import Path
import re
import sys
from .train import rows,read,dump,sha
from ..tutor_evolve20.lesson import engine


def main(out):
    root = out.parent
    tok = engine()
    labels = {99590:'答',99190:'做',69103:'算',32664:'对',28726:'错',106670:'错了'}
    assert all(tok.decode([k])==v for k,v in labels.items())
    src = root/'materials03/fit.jsonl'
    assert sha(src) == read(src.parent/'manifest.json')['fit']
    source = rows(src)
    inputs = {'fit':sha(src)}
    stats = {}
    seen = {}
    for g in 'ABCDE':
        folder = root/('traceAE01' if g in 'AE' else 'traceD01' if g=='D' else 'traceCB01')
        p = folder/g/'rollouts.jsonl'
        receipt = read(folder/'verified.json')[g]
        assert receipt['n']==128 and receipt['steps']==32 and receipt['hashes']['rollouts.jsonl']==sha(p)
        inputs[g] = sha(p)
        items = rows(p)
        assert len(source)==len(items)==128
        signal = []
        errors = []
        form_counts = Counter()
        for i,(r,x) in enumerate(zip(items,source,strict=True),1):
            t=r['gold']
            assert r['id']==x['id'] and r['i']==i-1 and t==x['full'] and t[-1]==151645
            assert r['keep']==[1]*len(t) and r['ce_weight']==(1 if g=='A' else .5)
            assert r['input_shift_verified'] and r['student_offset']==len(r['prompt'])-1
            assert len(t)==len(r['ce_gradient']) and 0<=r['ce_error']<.012
            text=tok.decode(t,skip_special_tokens=True)
            assert text==x['content']
            found=[]
            for j,n in enumerate(t):
                match = j and t[j-1] in (99590,99190,69103)
                if not (n in (28726,106670) or (n==32664 and match)):
                    continue
                norm = r['ce_gradient'][j]
                assert math.isfinite(norm) and norm>=0
                sample = tok.decode(t[max(0,j-12):j+13],skip_special_tokens=True)
                if match:
                    phrase = labels[t[j-1]]+labels[n][0]
                    form_counts[phrase]+=1
                    found.append(phrase)
                    if n==32664:
                        signal.append(norm)
                else:
                    phrase = labels[n]
                key = (i,j,r['student_offset']+j,n,phrase,sample)
                seen.setdefault(key,{})[g]=norm
            assert found==re.findall('[做答算][对错]',text)
            errors.append(r['ce_error'])
        assert form_counts=={'答对':33,'做对':55,'算对':6}
        assert len(signal)==94 and min(signal)>0
        stats[g] = dict(forms=form_counts,n=len(signal),min_norm=min(signal),max_norm=max(signal),
                        nonzero=sum(v>0 for v in signal),max_relative_ce_error=max(errors))
    assert len(seen)==100 and all(set(t)==set('ABCDE') for t in seen.values())
    csvfile=out/'原始位置与梯度.csv'
    with csvfile.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['训练行','标签位置从0起','输出位置从0起','目标ID','词组或单字','上下文','A','B','C','D','E'])
        for key,norms in seen.items():
            w.writerow([*key,*(norms[k] for k in 'ABCDE')])
    result = dict(people=len({k[0] for k in seen if k[3]==32664}),jobs=stats,inputs=inputs,
                  source=sha(Path(__file__)),csv=sha(csvfile),api=0,updates=0)
    assert result['people']==87
    dump(out/'verified.json',result)
    print(stats)


if __name__=='__main__':
    main(Path(sys.argv[1]))
