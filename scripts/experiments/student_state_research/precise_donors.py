"""Expose only verified donor indices for use by the locked logistic design."""
from common import *
from swap import GROUPS
def run(out,origin='ms_full01'):
    src=source(origin)
    assert read(src/'verified.json')['mode']=='full'
    checkfile(HERE/'swap.py',read(src/'settings.json')['donor_code'])
    sign(out,[src/'status.json'])
    save(out/'settings.json',dict(folder=origin,groups=GROUPS,caliper=.05))
    data=[]
    for f in range(6):
        a=src/f'donors{f}.npz';b=out/f'fold{f}.npz'
        checkfile(a,read(src/'status.json')['files'][a.name]['sha256'])
        shutil.copyfile(a,b);assert sha(a)==sha(b)
        with np.load(a) as z:data.append(dict(f=f,counts={k:int(np.sum(z[k]>=0)) for k in GROUPS}))
    lines(out/'samples.jsonl',data);print('checked donors',len(data))
