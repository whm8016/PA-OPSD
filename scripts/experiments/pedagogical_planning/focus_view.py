"""A local demonstration of the program intervention and a separate within-pupil contrast."""
from .common import *
from .events import bank
from .focus_audit import strip_intro
def run(out,stage):
    info=load(pin(stage,root=NEW))
    checked=load(pin(info['stage'],root=NEW))
    released=load(pin(checked['package'],root=NEW))
    clean=bank()
    items={}
    for r in rows(pin(checked['package'],'samples.jsonl',NEW)):
        q=r['q']
        items[q]=dict(**r,question=re.sub(r'[\u200b-\u200f\ufeff]','',clean[q]['body']),image=bool(clean[q]['image']),steps={})
    for row in rows(pin(released['stage'],'samples.jsonl',NEW)):
        t=items[row['q']];p=row['plan'];t['pool']=row['split']
        t['steps'][p]=dict(prior=row['prior'],body=row['body'],core=strip_intro(row['prior']),newcore=strip_intro(row['body']))
    assert all(len(v['steps'])==27 for v in items.values())
    assert len(items)==20
    arms={(x['u'],x['style'],x['arm']):x for x in rows(pin(info['readout'],'samples.jsonl',NEW))}
    data={}
    for t in rows(pin(stage,'samples.jsonl',NEW)):
        u=t['u'];style=t['scheme'];var=t['condition']
        if style not in ('short','long'):continue
        orig=arms[u,style,var]
        assert orig['out']['shown']==t['full_prior'] and orig['out']['action']==t['plan']
        assert items[t['q']]['steps'][t['plan'][:2]+'XN'+t['plan'][-1]]['body']==t['current']
        d=data.setdefault(u,dict(u=u,q=t['q'],short={},long={}))
        assert d['q']==t['q']
        d[style][var]=dict(plan=t['plan'],given=orig['given'],header=t['prefix'],status=orig['out']['gate'],
              relation=orig['out']['relation'],prior=t['prior'],body=t['current'])
    assert len(data)==19 and all(len(d[style])==6 for d in data.values() for style in ['short','long'])
    stats=load(pin(stage,'groups.json',NEW))
    counts={st:{k[7:]:dict(n=v['n'],changed=v['current_stripped']) for k,v in stats[st]['changes'].items()
                if k.startswith('own_to_')} for st in ['short','long']}
    for style in counts:
        for arm,c in counts[style].items():
            assert sum(d[style][arm]['body']!=d[style]['own']['body'] for d in data.values())==c['changed']
    payload=dict(items=items,students=data,counts=counts)
    raw=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
    template=HERE/'focus_board.html'
    shutil.copyfile(template,out/'code'/template.name)
    assert read(template).count('/*RECORDS*/')==1
    target=out/'教学第一步.html'
    text(target,read(template).replace('/*RECORDS*/',raw))
    dump(out/'samples.jsonl',data.values())
    dump(out/'items.jsonl',items.values())
    write(out/'verified.json',dict(stage=stage,people=len(data),items=len(items),file=sha(target),layout=sha(template),
          source=sha(pin(stage,'samples.jsonl',NEW)),api=0,updates=0))
    print('pupils',len(data),'items',len(items),'controls',counts)
