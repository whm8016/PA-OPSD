"""Freeze rule vs learned selections without reading any gold data."""
from .live_gpu import ROOT,rows,dump,read,sha
from .cardpool import lines
from .live import fields
import joblib,numpy as np,json,random,sys,re
from pathlib import Path
B=ROOT.parent
F=B/'official_harness_20261222_r2'
Q=B/'selection_quality_20261222_r1'
def pick(r,order):
    seen={}
    for j in order:
        t=r['pool'][j]
        seen.setdefault(t['q'],t['pos'])
        if len(seen)==2:break
    return list(seen.values())
def stripped(t):
    t=t.split('\n知识点:')[0].split('\n',1)[1]
    return re.sub(r'question_\d+-image_\d+', '[图缺失]',t)
def run(out):
    pool=F/'pool01/features.joblib'
    assert sha(pool)==read(F/'pool01/status.json')['pool']
    data=joblib.load(pool)
    assert len(data)==560
    dump(out/'config.json',dict(code=sha(Path(__file__)),features=sha(pool),frozen=sha(F/'fit420/status.json'),
       api=0,seed=42,primary='one: structural rule vs 35D unmasked, score>=2; unconditioned',secondary='top2, recent_shared_correct, compact actual'))
    rng=random.Random(42)
    for part,ii in [('train',range(420)),('dev',range(420,560))]:
        fit=rows(F/f'fit420/{part}.jsonl')
        compact=rows(F/f'release02/{part}_compact.jsonl')
        records=[];jobs=[]
        for idx,x,y in zip(ii,fit,compact,strict=True):
            r=data[idx]
            assert x['id']==r['id']==y['id'] and len(r['h'])==199 and (x['fold']==0)==(part=='dev')
            p=r['pool'];X=r['x']
            rule=X[:,0]+X[:,33]+.55*X[:,26]+.6*X[:,30]+.4*X[:,31]+.35*X[:,4]+.25*np.exp(-X[:,5])
            # Same unfiltered candidate universe and tie policy for matched fixed budgets.
            rr=pick(r,np.argsort(-rule,kind='stable'))
            recent=pick(r,sorted(range(len(p)),key=lambda j:(X[j,3],X[j,4],j),reverse=True))
            learn=[v['pos'] for v in x['trace'][:2]]
            assert len(rr)==len(learn)==len(recent)==2
            pos=dict(rule=rr,recent=recent,learn=learn,compact=y['positions'])
            ids=sorted(set(sum(pos.values(),[])))
            rng.shuffle(ids)
            assert all(fields(r['h'][j-1])['qid']!=fields(r['now'])['qid'] for j in ids)
            labels={str(j):chr(65+i) for i,j in enumerate(ids)}
            records.append(dict(id=x['id'],idx=idx,now=r['now'],positions=pos,fold=x['fold'],labels=labels,
              docs={str(j):r['h'][j-1] for j in ids}))
            if part=='dev':
                jobs.append(dict(i=idx-419,question=stripped(r['now']),choices={labels[str(j)]:stripped(r['h'][j-1]) for j in ids}))
        lines(out/f'{part}.jsonl',records)
        if part=='dev':lines(out/'blind.jsonl',jobs)
        print(part,len(records),sum(len(x['docs']) for x in records),sum(x['positions']['rule'][0]==x['positions']['learn'][0] for x in records),flush=True)
    dump(out/'status.json',{k:sha(out/(k+'.jsonl')) for k in ['train','dev','blind']})
if __name__=='__main__':run(Path(sys.argv[1]))
