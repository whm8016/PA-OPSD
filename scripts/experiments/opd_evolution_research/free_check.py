"""Verify all raw inputs, exact batch alignment, decoded outputs and pilot reproduction."""
from .common import *
from collections import Counter
def run(out,stage):
    spec,r,cfg,done=audit_gpu(stage)
    assert not cfg['training'] and not cfg['trainable'] and done['unchanged'] and spec['planned_updates']==done['updates']==0
    assert done['weights']=={a:v['weights'] for a,v in spec['weights'].items()} and spec['snapshot']==parent_check()
    if 'teacher_mode' in spec:
        assert spec['teacher_mode']==read(use(spec['panel'],'info.json')).get('teacher_mode','joint')
        assert done['slots']=={a:dict(disabled=(196 if spec['teacher_mode']=='base' else 0),n=196) for a in spec['weights']}
    for a,t in done.get('restoration',{}).items():
        assert a in spec['weights'] and t['trainable']==0
        assert t['restored']==0 or (spec['teacher_mode']=='base' and t['restored']==392)
    f=use(spec['panel'],'tasks.jsonl')
    assert sha(f)==spec['dataset']
    samples=rows(f)[:spec['size']]
    assert rows(ROOT/stage/'payload/tasks.jsonl')==samples
    assert len(samples)==(min(len(rows(f)),spec['batch']) if spec['mode']=='pilot' else len(rows(f)))
    batch=spec['batch'];cap=spec['length']
    if spec['scope']=='review':
        from .reopen import add_turn
        src=read(use(spec['panel'],'info.json'))['origin']
        assert samples==[add_turn(x) for x in rows(use(src,'tasks.jsonl'))[:len(samples)]]
    if spec['scope']=='continuation':
        parent=read(use(spec['panel'],'info.json'))['origin']
        origin={x['idx']:x for x in rows(use(parent,'tasks.jsonl'))}
        for x in samples:
            z=origin[x['idx']]
            assert x['q']==z['q'] and x['u']==z['u'] and x['prefix']==z['cuts'][x['k']]
            assert x['prompts']=={k:z['prompts'][k] for k in 'PNM'}
    assert len(set((x['idx'],x['k']) for x in samples))==len(samples)
    ready={(x['idx'],x['k'],a,w):(i,x) for i,x in enumerate(samples) for a in spec['conditions'] for w in spec['weights']}
    seen={}
    def key(z):return z['idx'],z['k'],z['arm'],z['label']
    data=rows(r/'outputs.jsonl')
    for z in data:
        i,x=ready.pop(key(z))
        assert i==z['batch']*batch+z['position'] and z['position']<batch
        assert z['q']==x['q'] and z['u']==x['u']
        width=max(len(rec['prefix'])+len(v['ids'])+len(rec.get('trailer',[])) for rec in samples[(i//batch)*batch:(i//batch+1)*batch]
                  for v in rec['prompts'].values())
        pub=x['prompts'][z['arm']];ids=pub['ids'];n=len(ids)+len(x['prefix'])+len(x.get('trailer',[]))
        assert prompt(pub['messages'])==ids and z['width']==width and z['offsets']==[width-n,n]
        assert width+cap<=4096
        toks=z['tokens']
        assert len(toks)<=cap and not set(toks[:-1])&set(cfg['stops'])
        assert z['ended']==(toks[-1] in cfg['stops']) and (z['ended'] or len(toks)==cap)
        assert tokenizer().decode(toks,skip_special_tokens=True)==z['content']
        hp=z['params']
        assert not hp['do_sample'] and hp['max_new_tokens']==cap and hp['repetition_penalty']==spec['penalty']
        seen[key(z)]=z
    assert not ready and len(data)==done['n']
    if spec['mode']=='full':
        pilot=read(use(spec['pilot'],'verified.json'))
        for z in rows(use(spec['pilot'],'samples.jsonl')):assert seen[key(z)]==z,key(z)
    report=dict(ok=True,source=stage,mode=spec['mode'],scope=spec['scope'],panel=spec['panel'],dataset=spec['dataset'],
       n=len(data),models=spec['weights'],worker=spec['files']['free_gpu.py'],api=0,steps=0,
       empty=sum(not v['content'].strip() for v in data),capped=sum(not v['ended'] for v in data),
       in_tokens=sum(v['offsets'][1] for v in data),out_tokens=sum(len(v['tokens']) for v in data),
       seconds=done['seconds'],peak=done['peak'])
    plan=read(use(spec['panel'],'info.json'))
    if spec['scope']=='opening' and cap==224 and spec.get('teacher_mode')=='joint':
        earlier=rows(use(plan['paired'],'samples.jsonl'))
        prefix={key(z):z['tokens'] for z in earlier}
        report['reproduced_96']=sum(z['tokens'][:96]==prefix[key(z)] for z in data)
    report['teacher_mode']=spec.get('teacher_mode','joint')
    lines(out/'samples.jsonl',data)
    write(out/'verified.json',report)
    print({k:v for k,v in report.items() if k!='models'})
