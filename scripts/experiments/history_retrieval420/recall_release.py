"""Build the release, replay every development request and freeze all deployment inputs."""
from pathlib import Path
import sys,shutil,joblib
from threadpoolctl import threadpool_limits
from .tutor_harness import Harness,binding
from .rank_guard import final_card,rerank,enrich
from .live import diagnose
from .live_gpu import ROOT,sha,dump,read,rows
from .aligned_rank import SOURCE
from .cardpool import lines
from .rank_v3 import choose,features

def run(out,fit):
    status=read(fit/'status.json')
    assert all(sha(fit/k)==v for k,v in status.items())
    cfg=read(fit/'config.json')
    assert sha(Path(__file__).with_name('rank_v3.py'))==cfg['codes']['rank_v3.py']
    assert cfg['n']==420 and cfg['features']==sha(SOURCE/'pool01/features.joblib')
    b=out/'bundle';b.mkdir()
    for k in ['paths.json','diagnosis.joblib','policy.json']:shutil.copyfile(SOURCE/'release02/bundle'/k,b/k)
    shutil.copyfile(fit/'model.joblib',b/'model.joblib')
    # Same train-selected guard. At most two primary items, never forced beyond the valid set.
    rule=dict(reorder=read(out.parent/'budget01/policy.json')['reorder'],threshold=0.,limit=2,profile='recall')
    assert rule['reorder'] and read(out.parent/'budget01/grid.json')[51]['hit']==339
    assert sha(Path(__file__).with_name('rank_guard.py'))==read(out.parent/'budget01/config.json')['guard']
    dump(b/'guard.json',rule)
    dump(b/'binding.json',binding(b))
    h=Harness(b)
    src=ROOT/'pool01/public.jsonl'
    dump(out/'config.json',dict(raw=sha(src),fit=sha(fit/'status.json'),entry=sha(Path(__file__)),protocol=h.protocol,api=0,gpu=0))
    data=joblib.load(SOURCE/'pool01/features.joblib')
    inp=rows(src)
    assert len(data)==len(inp)==560
    folds={j:joblib.load(SOURCE/f'fit420/diag{j}.joblib') for j in range(1,6)}
    diag=rows(SOURCE/'fit420/train.jsonl')+rows(SOURCE/'fit420/dev.jsonl')
    decision=read(fit/'decision.json')
    picked=[]
    for i,x in enumerate(rows(fit/'oof.jsonl')):
        j=x['fold']
        assert x['i']==i and j==diag[i]['fold'] and i not in decision['folds'][str(j)]['fit']
        assert x['id']==data[i]['id']==diag[i]['id']
        prediction=diagnose(data[i]['v'],folds[j])
        assert prediction==diag[i]['prediction']
        picked.append(dict(**final_card(data[i],x['rank'][decision['choice']],prediction,h.paths,h.protocol,rule),fold=j))
    lines(out/'train.jsonl',picked)
    deployed=[]
    for i,x in enumerate(rows(fit/'dev.jsonl'),420):
        z=h.predict(inp[i])
        assert z['id']==x['id']==diag[i]['id'] and z['prediction']==diag[i]['prediction']
        # Machine-specific floating-point order may affect the last bit only.
        assert [(v['pos'],v['q']) for v in z['ranking']]==[(v['pos'],v['q']) for v in (rerank(enrich(data[i],x['selected'])) if rule['reorder'] else x['selected'])]
        assert z['public']==final_card(data[i],x['selected'],diag[i]['prediction'],h.paths,h.protocol,rule)['public']
        deployed.append(z)
        if i%20==19:print('live',i+1-420,flush=True)
    assert len(picked)==420 and len(deployed)==140
    lines(out/'dev.jsonl',deployed)
    dump(out/'status.json',dict(train=sha(out/'train.jsonl'),dev=sha(out/'dev.jsonl'),protocol=h.protocol))
if __name__=='__main__':
    out=Path(sys.argv[1])
    with threadpool_limits(1):run(out,out.parent/sys.argv[2])
