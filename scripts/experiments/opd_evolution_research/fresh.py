"""Repeat the math comparison on actual first-generation training prefixes, not rewritten prompts."""
from .common import *
def run(out,facts):
    f=read(use(facts,'info.json'));mask=f['mask']
    cfg=read(use(mask,'info.json'));stage=cfg['stage']
    study=read(use(stage,'verified.json'))
    assert study['phase']=='first' and study['mode']=='formal' and study['seed']=='42'
    lines0=rows(use(facts,'samples.jsonl'))
    views={x['idx']:x for x in rows(use(cfg['panel'],'tasks.jsonl'))}
    clips={x['idx']:x for x in rows(use(mask,'drafts.jsonl'))}
    old={v['idx']:v for v in rows(use('view01','tasks.jsonl'))}
    tasks=[];meta=[];positions=0
    for z in lines0:
        i=z['idx'];t=views[i];item=clips[i]
        y=item['tokens'][:]
        if item['ended']:assert y.pop() in [151645,151643]
        assert decode(y)==z['text'] and t['q']==z['q']==item['q'] and item['u']==z['u']
        kind='e' if z['error'] else 'p' if z['correct'] else 'u'
        prefix={'empty':[]}
        if y:prefix[kind]=y
        # Full original raw draft sans EOS. This is a tested suffix explanation, not a generated retraction.
        v=old[i];a=v['answers']
        tasks.append(dict(idx=i,q=t['q'],u=t['u'],prompts=t['prompts'],cuts=prefix,answers=a,positive=v['positive']))
        longest=max(len(p['ids']) for p in t['prompts'].values())+len(y)+max(map(len,a))
        assert longest<4096
        meta.append(dict(idx=i,q=t['q'],u=t['u'],code=item['code'],k=kind,n=len(y),width=longest,step=item['step'],ended=item['ended']))
        positions+=3*len(prefix)*sum(map(len,a))
    pick=[max(meta,key=lambda x:x['width'])['idx']]
    for label in 'pe':
        pick.extend(x['idx'] for x in [max([r for r in meta if r['k']==label],key=lambda x:x['n'],default=meta[0])])
    pilot=list(dict.fromkeys(pick+[meta[0]['idx'],meta[1]['idx']]))
    tasks.sort(key=lambda x:pilot.index(x['idx']) if x['idx'] in pilot else x['idx']+100)
    lines(out/'tasks.jsonl',tasks);lines(out/'samples.jsonl',meta)
    info=dict(facts=facts,mask=mask,source=stage,positions=positions,runs=list('PNM'),teacher_mode=study['teacher_mode'],
              pilot=pilot,n=len(tasks),old='view01',panel=cfg['panel'],bank=cfg['bank'],updates=0,api=0)
    write(out/'info.json',info);print(info)
