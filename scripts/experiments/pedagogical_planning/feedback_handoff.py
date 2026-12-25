"""Small, train-only diagnostic on real prompts. No learning target for assistance."""
from .common import *
from .phrases import VIEWS,group,construct,binder
from .events import key
from .panels import encoder
def run(out,audit,package):
    cfg=load(pin(audit,root=NEW));pkg=load(pin(package,root=NEW))
    assert cfg['checked'] and cfg['extension']=='phrases' and cfg['split']=='train'
    group0=group('train',cfg['gate'])
    assert len(group0)==8 and all(1<=t['u']<=420 for t in group0)
    roster,tasks=construct('math',group0)
    base=load(pin(cfg['gpu'],root=NEW))['panel']
    assert rows(pin(base,'tasks.jsonl',NEW))==list(tasks.values())
    assert rows(pin(base,'samples.jsonl',NEW))==roster
    source=rows(pin(audit,'samples.jsonl',NEW))
    assert len(source)==len(roster)
    public=[];measurement=[];index={};matches=Counter();items={t['u']:t for t in group0}
    for r,x in zip(roster,source,strict=True):
        assert x['u'] in items and all(r[k]==x[k] for k in r)
        if r['which']!='use':continue
        t=items[x['u']];k=key(t)
        first=tasks[x['jobs']['short'][0][1]]
        prompt=first['messages'];ids=first['ids']
        assert all(tasks[j]['ids']==ids and tasks[j]['messages']==prompt for v in x['jobs'].values() for _,j in v)
        assert public_ids(encoder(),prompt)==ids
        assert k[0] not in str(prompt) and k[2] not in str(prompt)
        suffix={}
        for style in ['short','long']:
            cur={}
            for pair,name in r['jobs'][style]:
                z=tasks[name]
                for i,v in enumerate(pair):
                    cur[v]=z['alternatives'][i]
                    assert cur[v]==encoder().encode(x['options'][v][style],add_special_tokens=False).ids+[151645]
            assert set(cur)==set('PRBN') and len({len(t) for t in cur.values()})==1
            suffix[style]=cur
        pupil=next(j for j,w in enumerate(group0,1) if t['u']==w['u'])
        sid=f"T{pupil:02d}"
        key0='_'.join([sid,r['view'],r['condition']])
        public.append(dict(code=key0,messages=prompt,ids=ids,alternatives=suffix))
        cards=binder().offer(*k).cards
        assert len(cards)<=1
        y=cards[0][1].correct if cards and r['condition']!='none' else None
        assert y==r['outcome']
        visible=y if r['condition']=='own' else None
        # P/R are explicitly tied to a correct/wrong fact; factual consistency is not pedagogical optimality.
        permitted='N' if y is None else ('BN' if visible is None else ('PBN' if visible else 'RBN'))
        assert not cards or (cards[0][1].time not in str(prompt) and '['+cards[0][1].q+']' not in str(prompt))
        measurement.append(dict(code=key0,train=True,student=sid,view=r['view'],condition=r['condition'],visible=visible,
            fact_compatible=permitted,short=x['short'],long=x['long']))
        index[t['u'],r['view'],r['condition']]=(key0,ids)
        if r['condition']=='own':
            for typ in ['short','long']:
                matches[typ]+=x[typ]['winner']==('N' if y is None else 'P' if y else 'R')
    paired=[]
    q2288=[t for t in group0 if t['q']=='2288' and binder().offer(*key(t)).cards]
    assert len(q2288)==2
    a,b=sorted(q2288,key=lambda t:binder().offer(*key(t)).cards[0][1].correct,reverse=True)
    assert {binder().offer(*key(t)).cards[0][1].q for t in q2288}=={'2424'}
    for v in VIEWS:
        p,correct=index[a['u'],v,'own'];r,wrong=index[b['u'],v,'own']
        h,conceal=index[a['u'],v,'hidden'];k2,other=index[b['u'],v,'hidden']
        assert conceal==other
        edit=[j for j,col in enumerate(zip(correct,wrong,conceal,strict=True)) if len(set(col))>1]
        assert len(edit)==1
        i=edit[0]
        assert [encoder().decode([z[i]]) for z in [correct,wrong,conceal]]==['对','错','？']
        paired.append(dict(view=v,positive=p,negative=r,masked=[h,k2],token_index=i))
    assert len(measurement)==len(public)==96 and len(set(t['code'] for t in public))==96
    folder=out/'delivery';folder.mkdir()
    dump(folder/'prompts.jsonl',public);dump(folder/'audit_only.jsonl',measurement);dump(folder/'pair_index.jsonl',paired)
    text(folder/'README.md',read(HERE/'反馈回放说明.md'))
    cfg0=load(NEW/cfg['gpu']/'result/config.json')
    h={f.name:sha(f) for f in folder.iterdir()}
    meta=dict(files=h,train_only=True,people=8,conditions=len(public),unique_prompts=len(set(tuple(p['ids']) for p in public)),
       revision=cfg0['revision'],adapter=cfg0['adapter'],tokenizer=sha(TOKENIZER),release=pkg['release'],
       protocol=sha(NEW/'中文选项约定.md'),seed=1218,api=0,updates=0)
    write(folder/'manifest.json',meta)
    dump(out/'samples.jsonl',paired)
    write(out/'verified.json',dict(manifest=sha(folder/'manifest.json'),package=package,stage=audit,
       matches=matches,**meta))
    print('training diagnostics only',matches,meta['conditions'],meta['unique_prompts'])
