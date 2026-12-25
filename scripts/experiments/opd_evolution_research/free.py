"""Launch frozen greedy generation only. The payload carries zero reference answers."""
from .common import *
from .ship import package
def parent():
    pre=read(use('access01','ready.json'))
    return dict(weights=pre['snapshot'],files=pre['parent'])
def run(out,panel,stage,gate='none',weights='none'):
    setting=read(use(panel,'info.json'));f=use(panel,'tasks.jsonl');tasks=rows(f)
    spec={k:setting[k] for k in ('scope','conditions','length','batch','penalty','planned_updates')}
    spec.update(panel=panel,mode=stage,pilot=gate,dataset=sha(f),weights={'origin':parent()},
                teacher_mode=setting.get('teacher_mode','joint'))
    assert spec['planned_updates']==0
    if weights!='none':spec['weights']=read(use(weights,'weights.json'))
    assert stage in ('pilot','full')
    if spec['scope']=='public':
        assert all(list(x['prompts'])==spec['conditions']+['width'] for x in tasks)
        assert all(not x['prefix'] and not x.get('trailer') for x in tasks)
        assert weights==panel and 'width' not in spec['conditions']
    else:assert all(list(x['prompts'])==spec['conditions'] for x in tasks)
    assert all(not set(('answers','positive','target','gold','label'))&set(x) for x in tasks)
    if stage=='pilot':tasks=tasks[:spec['batch']]
    else:
        prior=read(use(gate,'verified.json'))
        assert prior['ok'] and prior['mode']=='pilot' and prior['worker']==sha(out/'code/free_gpu.py')
        assert prior['dataset']==sha(f) and prior['models']==spec['weights'] and prior['panel']==panel
    package(out,tasks,spec,['free_gpu.py'],'free_gpu.py',5400)
