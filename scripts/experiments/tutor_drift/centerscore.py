"""Out-of-fold paired comparisons of learned interventions."""
from pathlib import Path
from statistics import mean
import sys
from ..tutor_handoff.pack import rows,dump,load,write,digest
from ..tutor_replay.joint_eval import paired
from .score import measures

def run(root,src,added,out):
    out.mkdir()
    for folder in [src,added]:
        rec=load(folder/'done.json')
        for x,h in rec['files'].items():assert digest(folder/x)==h
        for x,h in rec['hashes'].items():assert digest(Path(x))==h
    data=rows(root.parent/'tutor_replay_20261216_r1/input01/train.jsonl')
    Q=[x['q'] for x in data]
    samples=[];summary={}
    seeds=[1216,42,314,2718,2026]
    for mode,d in [('normal',src),('constant',added/'constant'),('center',added/'center')]:
        for arm in ['ce','both','drift']:
            tag=mode+'_'+arm
            for fold in range(5):
                base=d/f'fold{fold}'
                ix=load(base/'index.json')
                assert ix['held']==load(src/f'fold{fold}/index.json')['held']
                for seed in seeds:
                    obj=load(base/f'{seed}_{arm}.json')
                    assert obj['sha']==digest(base/f'{seed}_{arm}.safetensors')
                    z=obj['epochs'][-1]['held']
                    for t,j in enumerate(ix['held']):
                        x=data[j]
                        m=measures(z['mean'][t],obj['probe']['mean'][t],z['top'][t],x['edits'])
                        samples.append(dict(j=j,q=x['q'],arm=tag,seed=seed,fold=fold,**m))
            g=[r for r in samples if r['arm']==tag]
            assert len(g)==215
            by_i=[[r for r in g if r['j']==i] for i in range(43)]
            assert all([t['seed'] for t in lst]==seeds for lst in by_i)
            summary[tag]={k:[mean(r[k] for r in lst) for lst in by_i] for k in m}
    write(out/'all.jsonl',samples)
    scores={k:{m:mean(v) for m,v in vals.items()} for k,vals in summary.items()}
    comparisons={}
    for group in ['ce','both','drift']:
        left='center_'+group
        for right in [f'normal_{group}',f'constant_{group}','center_ce','normal_ce','normal_both']:
            if left==right:continue
            comparisons[left+'-'+right]={k:paired(Q,[u-v for u,v in zip(seq,summary[right][k])]) for k,seq in summary[left].items()}
    dump(out/'metrics.json',dict(source=digest(added/'done.json'),entry=digest(Path(__file__)),scores=scores,paired=comparisons))
    for k,v in scores.items():print(k,*[round(v[x],4) for x in ['low','joint','original','wording','first','bias']])
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[3],root/sys.argv[4],root/sys.argv[2])
