"""Exploratory token location and recall analysis. No change to the training objective."""
from .run import *
from statistics import mean
import numpy as np
from sklearn.metrics import roc_auc_score
o=O/sys.argv[1];o.mkdir()
fit=rows(O/'probe02/fit.jsonl')
probes=rows(O/'probe02_p128/result/results.jsonl')
revision=rows(O/'queue01_rev128/result/results.jsonl')
assert read(O/'queue01_rev128/verified.json')['counts']=={'对':97,'错':21}
q=[r['public'][1]['content'].splitlines()[1] for r in fit]
assert len(fit)==len(probes)==len(revision)==128 and len(set(q))==57
group=sorted(set(q))
w=np.random.default_rng(42).multinomial(57,[1/57]*57,20000)[:,[group.index(i) for i in q]]
def stats(v):
    return dict(diff=mean(v),ci=np.quantile(w@v/w.sum(1),[.025,.975]).tolist())
pieces={};levels={}
for k in ('evidence','math','combined'):
    delta=[np.array(t['loss'][k])-t['loss']['public'] for t in probes]
    pieces[k]={label:stats([float(np.mean(r[s])) for r in delta]) for label,s in (
        ('1-8',slice(0,8)),('9-32',slice(8,32)),('33-to-last-before-EOS',slice(32,-1)),('eos',-1))}
valid=[r for r in revision if r['values']]
for k in valid[0]['values']:
    scores=[r['values'][k]['margin'] for r in valid]
    truth=[int(r['truth']=='对') for r in valid]
    levels[k]=dict(auc=roc_auc_score(truth,scores),means_by_truth={label:mean(r['values'][k]['margin'] for r in valid if r['truth']==label) for label in '对错'})
manifest=dict(ids=[r['id'] for r in fit],entry=sha(Path(__file__)),probe=sha(O/'probe02_p128/result/results.jsonl'),
    trial=sha(O/'queue01_rev128/result/results.jsonl'),seed=42)
dump(o/'manifest.json',manifest)
dump(o/'results.json',dict(positions=pieces,margins=levels))
print(pieces['combined'],levels)
