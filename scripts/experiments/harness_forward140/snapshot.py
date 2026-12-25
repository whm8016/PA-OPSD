from .common import *
from ..history_retrieval420.live_gpu import transit,host
import sys
out=Path(sys.argv[1])
_,scp=transit(21592)
files=['study_cards/content_compare.py','study_cards/plan_a/train.py','diagnosis_probe/train_official_labels.py','action_distillation/mlp.py']
for k in files:
    p=out/k.split('/')[-1]
    scp(host+':opsd-bupt/runs/matched420_bupt_20261215_r1/scripts/experiments/'+k,p)
    print(k,sha(p))
dump(out/'verified.json',{f.name:sha(f) for f in out.glob('*.py')})
