from . import *
from ..dk_teacher128 import PANEL
d=R.parent/'dk_teacher128_20261220_r1/draft.jsonl'
v=R.parent/'reliable128_20261221_r1/final01/fit.jsonl'
a=R.parent/'equal420_20261221_r1/plan.json'
b=R.parent/'main24_20261221_r1/equal_fit02/payload/fit.jsonl'
dump(R/'plan.json',dict(sources={str(x):sha(x) for x in [d,v,a,b,PANEL]},parent=BASE,seed=42,batch=4,lr=5e-5,
 fit=[x['id'] for x in rows(v)],dev=read(a)['dev_ids'],budget={'batch':4,'limit':192},api_limit=1000,
 probe=dict(A='public',B='historic grounded teacher suffix, public fixed to original SFT draft',C='reliable128 final01',steps=0,
 pre='First history cue, annotated early math relation, first non-recall question clause when available. Deduplicate equal continuations.',
 outcome='Blind audit of generated branches after one forced token. Per person average changes over available unique positions, zero change where none. Count rescues and harms by role and overall. Unresolved never counted as success. All 128.'),
 training=dict(A='CE',B='CE and public online teacher',C='CE and verified teacher online',D='CE and verified teacher with fixed sampling',kl='all valid student tokens weight 1',joint=[.5,.5],steps=32),
 evaluation='140 fixed public prompts per arm. Original Content 4-dimension mean, paired by person, bootstrap 20000 by question. No sealed data.'))
