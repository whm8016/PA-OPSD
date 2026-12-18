"""Condition on a real observed opening. Two factors and two existing checkpoints."""
import sys
from ..tutor_balance.engine import Engine,room
from ..tutor_repair.task import read,rows,write,add,Path,digest
def prepare(o):
    from ..tutor_handoff.pack import G
    from ..tutor_recover.study import encode
    from .prepare import PRE,TOK,Tokenizer,target,facts,START
    b=o.parent;o.mkdir()
    tok=Tokenizer.from_file(str(TOK))
    w=G/'adapter/adapter_model.safetensors'
    assert digest(w)==read(PRE/'fit01/result/config.json')['parent']
    def cfg(x):
        v=read(x.parent/'adapter_config.json')
        v['target_modules']=sorted(v['target_modules'])
        return v
    assert cfg(w)==cfg(START)
    d=PRE/'fit01/result'
    ss=rows(d/'steps.jsonl')
    for k in (1,2,3):
        steps=[t for t in ss if t['tag']=='live'+str(k)]
        ex=read(d/f'live{k}_examples.json')
        assert len(ex)==48 and len(steps)==6
        for j,x in enumerate(ex):
            lab=[v for v in steps[j//8]['labels'][j%8] if v>=0]
            assert lab==x['target'] and tok.decode(lab)==x['text']
            assert x['text'].endswith(('你做对了。','你做错了。')) and x['text'].count('。')==1
            add(o/'prior.jsonl',dict(i=x['i'],generation=k,target=x['target'],text=x['text']))
    ts=rows(b/'panel01/gate.jsonl')
    bank=rows(b/'input01/prompts.jsonl')
    assert digest(b/'gpu01/drafts.jsonl')==read(b/'gpu01/done.json')['sha']
    paths=rows(b/'gpu01/drafts.jsonl')
    for j,(y,t) in enumerate(zip(paths,bank,strict=True)):
        a=ts[j//2]; assert t['prompt']==y['prompt'] and t['id']==y['id']==a['id']
        mark='做对' if target(a) in facts(a)[1] else '做错'
        head=f"小同学，之前的[{target(a)}]你{mark}了。"
        tokens=tok.encode(head,add_special_tokens=False).ids
        valid=tokens==y['tokens'][:len(tokens)]
        add(o/'eligibility.jsonl',dict(j=j,i=t['i'],valid=valid,match=y['content'].startswith(head+'当时你')))
        if not valid:continue
        pre,post=t['public'][0]['content'].removeprefix(a['public'][0]['content']).split('照下面的')
        post='照下面的'+post
        assert encode(a,pre+post,tok)['prompt']==y['prompt']
        for name,tail in [('public',''),('cue',pre),('note','\n'+post),('both',pre+post)]:
            x=encode(a,tail,tok)
            add(o/'matrix.jsonl',dict(i=t['i'],arm=t['arm'],j=j,kind=name,prompt=x['prompt'],tokens=tokens))
    write(o/'manifest.json',dict(weight=str(w),parent=digest(w),matrix=digest(o/'matrix.jsonl'),plan=digest(b/'续写对照.md')))
def run(o,src):
    import torch
    from safetensors.torch import load_file
    b=o.parent;d=b/src;cfg=read(d/'manifest.json')
    assert cfg['matrix']==digest(d/'matrix.jsonl') and cfg['parent']==digest(cfg['weight'])
    o.mkdir()
    net=Engine(o,[]);net.net.eval()
    assert net.tok.encode('当时你',add_special_tokens=False)==[101075,56568]
    jobs=rows(d/'matrix.jsonl')
    prior=load_file(cfg['weight'])
    alt=torch.cat([prior.pop(k.replace('.default.','.')).float().flatten() for k in net.params])
    assert not prior and alt.shape==net.start.shape
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        for name,flat in [('live3',net.start),('joint42',alt)]:
            net.put(flat)
            for j in range(0,len(jobs),2):
                room()
                part=jobs[j:j+2]
                x=[t['prompt']+t['tokens']+[101075] for t in part]
                ids=torch.full((len(x),max(map(len,x))),151645,device='cuda',dtype=torch.long)
                mask=torch.zeros_like(ids)
                for n,v in enumerate(x):
                    ids[n,-len(v):]=ids.new_tensor(v);mask[n,-len(v):]=1
                pos=mask.cumsum(1).sub(1).clamp_min(0)
                h=net.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,return_dict=True).last_hidden_state
                prob=net.head(h[:,-2:]).float().softmax(-1)
                assert torch.isfinite(prob).all()
                for t,z in zip(part,prob,strict=True):
                    a=float(z[0,101075]);c=float(z[1,56568])
                    add(o/'prob.jsonl',dict(i=t['i'],j=t['j'],arm=t['arm'],kind=t['kind'],model=name,p1=a,p2=c,p=a*c,top=int(z[0].argmax())))
                if j%24==0:print(name,j,flush=True)
            assert torch.equal(flat,net.flat()) and net.frozen()
        net.put(net.start)
        assert torch.equal(net.flat(),net.start) and net.frozen()
    write(o/'done.json',dict(n=2*len(jobs),sha=digest(o/'prob.jsonl'),steps=0,restored=True,weights=cfg['parent']))
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(Path(sys.argv[2]))
    else:run(Path(sys.argv[1]),sys.argv[2])
