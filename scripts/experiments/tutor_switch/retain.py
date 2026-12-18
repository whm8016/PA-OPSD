"""Keep the original as an outside option. Exploratory, uses frozen scores."""
from pathlib import Path
import sys
import numpy as np
from .fit import load,rows,write,dump,digest,SEEDS
from .score import boot,bounds

def run(out):
    out.mkdir();root=out.parent
    result={}
    for pool in ['seven','six']:
        d=rows(root/f'fit02/{pool}.jsonl');s=rows(root/f'match01/{pool}.jsonl')
        assert all(t['i']==a['i'] for t,a in zip(d,s,strict=True))
        q=[t['q'] for t in d]
        base=np.zeros(len(d),int);ix=np.arange(len(d))
        def decide(z,budget=None):
            val=np.array(z);choice=base.copy()
            for i,t in enumerate(d):
                eligible=[0]+t['eligible']
                j=max(eligible,key=lambda j:val[i,j])
                if val[i,j]>val[i,0]:choice[i]=j
            if budget is not None:
                assert sum(choice>0)>=budget
                order=np.argsort(-(val[ix,choice]-val[:,0]),kind='stable')
                choice[order[budget:]]=0
            return choice
        scores={k:[a['scores'][k] for a in s] for k in ['full_sd','raw_sd','last','full','prm']}
        plans={k:[decide(z)] for k,z in scores.items()}
        match=['last','raw_sd','prm','full_sd']
        count=min(sum(plans[k][0]>0) for k in match)
        for k in match:plans[k+'_matched']=[decide(scores[k],count)]
        plans['forced_rule']=[np.array([t['choice']['cautious_full'] for t in d])]
        plans['parent']=[base]
        for mode in ['adaptive','frozen','random']:
            plans[mode]=[decide([t['gains'][mode+'_'+str(seed)+'_3'] for t in d]) for seed in SEEDS]
        a=np.array([t['values'] for t in s])
        rows_out=[]
        for i,t in enumerate(s):
            rows_out.append(dict(i=t['i'],q=t['q'],choice={k:[int(p[i]) for p in l] for k,l in plans.items()}))
        write(out/f'{pool}.jsonl',rows_out)
        denom=np.array([[[f['ok'],f['outside']] for f in t['flags']] for t in d])
        pool_result={}
        for k,ps in plans.items():
            picked=np.mean([a[ix,p] for p in ps],0)
            diff=np.array([a[ix,p]-a[:,0] for p in ps])
            flags=np.mean([denom[ix,p] for p in ps],0).sum(0)
            entry=dict(switch=float(np.mean([sum(p>0) for p in ps])),cite=float(flags[0]),outside=float(flags[1]),
                delta=[boot(q,z) for z in diff.mean(0).T[:2]])
            if pool=='seven':
                entry.update(totals=picked.sum(0).tolist(),up=np.maximum(diff,0).mean(0).sum(0).tolist(),down=np.maximum(-diff,0).mean(0).sum(0).tolist())
            else:
                entry.update(loss=float(np.mean((diff[:,:,1]<0).sum(1))),gain=float(np.mean((diff[:,:,0]>0).sum(1))))
                bound=rows(root/'score02/six.jsonl')
                def paired(p):
                    diff=[]
                    ref='full_sd_matched' if k.endswith('_matched') else 'full_sd'
                    for t,j,h in zip(bound,plans[ref][0],p,strict=True):
                        lo,hi=bounds(dict(source={'a':t['arms'][j],'b':t['arms'][h]},scores=t['score']),{'a':1,'b':-1})
                        diff.append([lo[4],hi[4]])
                    return diff
                entry['full_sd_minus_method']=[boot(q,z) for z in np.mean([paired(p) for p in ps],0).T]
            pool_result[k]=entry
            print(pool,k,entry['switch'],entry['cite'],entry.get('totals',np.round([j[0] for j in entry['delta']],5)),entry.get('down',[entry.get('loss')]))
        result[pool]=pool_result
    dump(out/'done.json',dict(entry=digest(Path(__file__)),plan=digest(root/'保留原稿约定.md'),results=result,hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
