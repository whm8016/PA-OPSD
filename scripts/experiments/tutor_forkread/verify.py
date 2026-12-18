"""Verify saved first steps and separate cached logits from actual decoder transformations."""
from .audit import *
from statistics import mean
def verify(o,stage):
    b=o.parent;o.mkdir()
    src=b/(stage+'_in');d=b/stage;out=d/'result';prior=b/'fit02/result'
    assert read(d/'returned.json')==dict(rc='0',sha=digest(d/'return.tar'))
    m=read(src/'manifest.json');r=read(out/'done.json');c=read(out/'config.json')
    orig=read(b/'fit02_in/manifest.json')
    assert m['replay_of']==digest(b/'fit02_in/manifest.json')
    assert all(m[k]==orig[k] for k in orig if k not in ('stage','code'))
    assert all(digest(src/f)==h for f,h in m['files'].items())
    assert c['input']==digest(src/'manifest.json') and m['code']['worker.py']==digest(d/'worker.py')
    assert c['stage']==m['stage']==stage and r['models']==m['sha'] and r['steps']==r['api']==0
    cp=read(prior/'config.json')
    for f in ['base','parent','seed','device','torch','tf','peft','code','plan']:assert c[f]==cp[f]
    assert r['sha']==digest(out/'recheck.jsonl') and r['settings']==digest(out/'settings.json')
    cfg=read(out/'settings.json')
    labels=[(t['net'],t['arm'],t['i']) for t in rows(out/'recheck.jsonl')]
    assert len(labels)==len(set(labels))==600
    ordered=[t['i'] for t in rows(src/'anchors.jsonl')]
    select={v['i'] for v in rows(src/'anchors.jsonl') if v['at_risk']}
    by={(x['net'],x['arm'],x['i']):x for x in rows(prior/'fork.jsonl')}
    by.update({(x['net'],x['arm'],0):x for x in rows(prior/'math.jsonl')})
    actual={}
    for net in NETS:
        for arm in GEN:
            for i,v in zip(ordered,rows(prior/(net+'_'+arm+'.jsonl')),strict=True):actual[net,arm,i]=v['suffix'][0]
        for arm in MODES:actual[net,arm,0]=by[net,arm,0]['suffix'][0]
    stats=Counter();tables={};maxgap=0;penalty=0
    for y in rows(out/'recheck.jsonl'):
        k=(y['net'],y['arm'],y['i']);x=by[k]
        suffix='main' if k[2] else 'math'
        recheck=max(abs(x['choice'][u]['logit']-y['f_info']['options'][u]['z']) for u in m['subjects'])
        maxgap=max(maxgap,y['gap']);penalty=max(penalty,y['penalty_gap'])
        v=dict(net=k[0],arm=k[1],i=k[2],before=x['mode'],repeat=y['forward'],cached=y['raw'],processed=y['chosen'],actual=actual.get(k),
               diff=recheck,penalty_gap=y['penalty_gap'],gap=y['gap'])
        for z in ['raw','proc','f']:
            v[z]=sum(y[z+'_info']['options'][u]['p'] for u in ['你','我们'])
        add(o/'checks.jsonl',v)
        if k[2] in select:
            group=tables.setdefault(k[0]+'_'+k[1],[]);group.append(v)
        if k in actual:
            stats[suffix+'_count']+=1
            stats[suffix+'_original_mismatch']+=int(x['mode']!=actual[k])
            stats[suffix+'_new_mismatch']+=int(y['chosen']!=actual[k])
            stats[suffix+'_replay_forward_mismatch']+=int(y['forward']!=x['mode'])
            stats[suffix+'_cached_change']+=int(y['forward']!=y['raw'])
            stats[suffix+'_processor_change']+=int(y['raw']!=y['chosen'])
            stats[suffix+'_processor_only']+=int(y['forward']==x['mode']==y['raw'] and actual[k]==y['chosen']!=y['raw'])
            stats[suffix+'_penalty_match']+=int(y['manual']==actual[k])
    means={k:{z:mean(t[z] for t in group) for z in ['raw','proc','f']} for k,group in tables.items()}
    result=dict(settings=cfg,stats=dict(stats),maxgap=maxgap,max_penalty_gap=penalty,means=means,checks=digest(o/'checks.jsonl'))
    write(o/'summary.json',result)
    print(cfg.get('repetition_penalty'),maxgap,penalty,dict(stats))
    for k in NETS:print(k,[round(means[k+'_'+m]['proc'],4) for m in GEN])
    write(o/'passed.json',dict(passed=True,verified_return=r['sha']))
if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2])
