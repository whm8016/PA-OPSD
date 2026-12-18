from .compile import *
from ..tutor_order.audit import diagnose
from ..tutor_admit.assess import blind
from ..tutor_claim.audit import verify_output
def audit(o,stage):
    b=o.parent;base=b/stage;d=base/'result';src=b/(stage+'_in')
    assert read(base/'returned.json')==dict(rc='0',sha=digest(base/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    ref=read(ORDER/'fit05/result/config.json')
    for key in ['code','parent','seed','base','torch','tf','peft','bf16']:assert c[key]==ref[key]
    assert c['stage']==m['stage']==stage and c['input']==digest(src/'manifest.json')
    assert done['entry']==m['code']['worker.py']==digest(base/'worker.py')==digest(HERE/'worker.py')
    assert digest(b/'准入.md')==c['plan']==m['plan'] and digest(b/'方案.md')==m['source'] and digest(b/'动作版.md')==m['compile']
    assert c['lr']==done['steps']==done['api']==m['steps']==m['api']==0
    assert done['penalty']==1.05 and done['versions']==m['versions']==read(b/'binding.json')['versions']
    assert done['batch']==m['batch']==12 and done['limit']==m['limit']==192
    for root,values in [(src,m['files']),(d,done['sha'])]:
        for f,v in values.items():assert digest(root/f)==v
    assert not m['disabled'] and m['arms']==ARMS and rows(src/'source.jsonl')==source()
    cards=cards2(b);assert cards==read(src/'cards.json')
    tok=Tokenizer.from_file(str(TOK));ts=panel24();conditions=prompts2(cards)
    assert rows(src/'plain.jsonl')==ts
    replay=rows(src/'replay.jsonl')
    assert replay==rows(ORDER/'fit05_in/hold.jsonl')[:16]
    adds={};by={}
    for name,sha in m['versions'].items():
        assert sha==digest(ORDER/'weights/pull05'/name/'adapter_model.safetensors')
        old=rows(ORDER/f'fit05/result/{name}.jsonl')[:16]
        for v,y,x in zip(replay,rows(d/('replay_'+name+'.jsonl')),old,strict=True):
            verify_output(v,y,tok,192);assert y['tokens']==x['tokens']
        for arm in (ARMS if name=='live3' else ['plain']):
            records=rows(src/(arm+'.jsonl'))
            ys=rows(d/(name+'_'+arm+'.jsonl'))
            for t,v,x in zip(ts,records,ys,strict=True):
                assert v==encode(t,conditions[arm],tok) and v['public'][1:]==t['public'][1:]
                verify_output(v,x,tok,192)
            adds[arm]=[len(v['prompt'])-len(t['prompt']) for t,v in zip(ts,records,strict=True)]
            by[name+'_'+arm]=ys
    assert len(by)==7
    o.mkdir();diagnose(o,ts)
    write(o/'lengths.json',adds)
    print('empty',sum(not x['content'].strip() for items in by.values() for x in items),'add',{k:sum(v)/24 for k,v in adds.items()})
    blind(o,ts,by)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
