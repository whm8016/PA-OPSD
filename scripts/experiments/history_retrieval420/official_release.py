"""Freeze an operating point from grouped pilot predictions, export all inputs before scoring."""
import sys,json,joblib,shutil
from pathlib import Path
from .official_live import signature,apply
from .live_gpu import ROOT,sha,read,rows,dump
from .cardpool import lines
from .official_policy import select
from threadpoolctl import threadpool_limits

def build(out):
    base=out.parent
    fit=base/'fit420'
    policy=read(fit/'rank0.json')
    grid=read(base/'fit128/grid.json')
    # Keep >=90% of hits of the two-slot pilot. Then minimize exposure to other items.
    threshold=max(t['threshold'] for t in grid if t['hit']>=.90*grid[0]['hit'])
    b=out/'bundle';b.mkdir()
    dump(b/'policy.json',dict(weights=policy['weights'],threshold=threshold))
    shutil.copyfile(fit/'diag0.joblib',b/'diagnosis.joblib')
    shutil.copyfile(ROOT/'pool01/paths.json',b/'paths.json')
    dump(b/'release.json',signature(b))
    dump(out/'config.json',dict(threshold=threshold,grid=grid,script=sha(Path(__file__)),bundle=sha(b/'release.json'),api=0))
    r=joblib.load(base/'pool01/features.joblib')
    models={j:(read(fit/f'rank{j}.json')['weights'],joblib.load(fit/f'diag{j}.joblib')) for j in range(6)}
    for split,n in [('train',420),('dev',140)]:
        z=rows(fit/(split+'.jsonl'))
        assert len(z)==n
        for prof in ['compact','sft420']:
            outrows=[]
            for t in z:
                i=t['i'];j=t['fold']
                assert t['id']==r[i]['id'] and (i>=420)==(j==0)
                x=apply(r[i],*models[j],threshold,prof)
                assert x['trace']==t['trace'] and x['prediction']==t['prediction']
                outrows.append(x)
            lines(out/f'{split}_{prof}.jsonl',outrows)
    dump(out/'status.json',dict(threshold=threshold,generated={f.name:sha(f) for f in out.glob('*.jsonl')}))
    print('threshold',threshold)
if __name__=='__main__':
    with threadpool_limits(1):build(Path(sys.argv[1]))
