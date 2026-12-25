"""One factor at a time. Public messages and template cannot change."""
from .common import *
def run(out,origin,verified,mode='joint'):
    p=read(use(origin,'info.json'))
    rows0=rows(use(origin,'tasks.jsonl'))
    data=read(use(verified,'verified.json'))
    assert mode in ('joint','base')
    assert p['scope']=='opening' and data['scope']=='opening' and data['mode']=='full'
    assert data['n']==96 and data['panel']==origin and data['dataset']==sha(use(origin,'tasks.jsonl'))
    assert p['length']==(96 if mode=='joint' else 224)
    assert all(len(v['ids'])+224<4096 for t in rows0 for v in t['prompts'].values())
    p.update(length=224,origin=origin,paired=verified,teacher_mode=mode,pre=sha(ROOT/'核查完整起草.md'))
    lines(out/'tasks.jsonl',rows0)
    lines(out/'samples.jsonl',rows(use(origin,'samples.jsonl')))
    assert sha(out/'tasks.jsonl')==data['dataset']
    write(out/'info.json',p);print(p)
