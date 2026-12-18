"""First generated step on the saved, identical prefixes, with all generation processors."""
import engine as e
import torch,sys
from task import read,write,rows,add,digest,status,Path
def stats(z,target):
    p=z.softmax(-1)
    return dict(argmax=int(z.argmax()),p=float(p[target]),logit=float(z[target]),entropy=float(-(p*p.clamp_min(1e-30).log()).sum()))
@torch.no_grad()
def run():
    m=read(e.D/'manifest.json')
    assert digest('plan.md')==m['plan'] and sys.argv[1]==m['stage'] and digest(__file__)==m['code']['worker.py']
    assert all(digest(e.D/f)==h for f,h in m['files'].items())
    paths={k:e.START if k=='parent' else Path('../../tutor_admit_20261217_r1/cycle03/result')/k for k in m['models']}
    for k,x in paths.items():assert digest(x/'adapter_model.safetensors')==m['sha'][k]
    e.load()
    write(e.O/'settings.json',e.net.generation_config.to_diff_dict())
    print('REPETITION',e.net.generation_config.repetition_penalty,flush=True)
    groups={k:rows(e.D/(k+'.jsonl')) for k in m['modes']};people=rows(e.D/'anchors.jsonl')
    math=read(e.D/'math.json');candidates=m['subjects']
    def probe(net,ps,who):
        ids,mask=e.pack(ps)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=e.net(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),logits_to_keep=1,use_cache=False).logits[:,-1].float()
            y=e.net.generate(ids,attention_mask=mask,max_new_tokens=1,do_sample=False,pad_token_id=e.tok.eos_token_id,
                    use_cache=True,return_dict_in_generate=True,output_logits=True,output_scores=True)
        raw=y.logits[0].float();proc=y.scores[0].float()
        q=e.net.generation_config.repetition_penalty
        recompute=raw.clone()
        seen=raw.gather(1,ids)
        recompute.scatter_(1,ids,torch.where(seen<0,seen*q,seen/q))
        for j,(name,i,u) in enumerate(who):
            choice=int(y.sequences[j,-1]);assert choice==int(proc[j].argmax())
            a=dict(net=net,arm=name,i=i,chosen=choice,raw=int(raw[j].argmax()),forward=int(f[j].argmax()),
                token=e.tok.decode([choice]),gap=float((raw[j]-f[j]).abs().max()),
                penalty_gap=float((recompute[j]-proc[j]).abs().max()),manual=int(recompute[j].argmax()),
                changes=int((proc[j]!=raw[j]).sum()),seen=bool((ids[j]==raw[j].argmax()).any()),first=[])
            for which,logits in [('raw',raw[j]),('proc',proc[j]),('f',f[j])]:
                logp=logits.log_softmax(-1)
                a[which+'_info']=dict(best=int(logits.argmax()),observed=float(logp[u].exp()),options={
                    k:dict(logp=float(logp[v]),p=float(logp[v].exp()),z=float(logits[v]),seen=v in ps[j]) for k,v in candidates.items()})
            for v in sorted(set([a['raw'],choice,a['forward']])):
                a['first'].append(dict(t=v,word=e.tok.decode([v]),before=float(raw[j,v]),after=float(proc[j,v]),seen=v in ps[j]))
            add(e.O/'recheck.jsonl',a)
    for k,path in paths.items():
        e.restore(path)
        assert not e.net.training and not torch.is_grad_enabled()
        probe(k,[groups[n][math['row']]['prompt']+math['prefix'] for n in m['modes']],[(n,0,math['wrong'][0]) for n in m['modes']])
        for start in [0,12]:
            for n,xs in groups.items():
                t=xs[start:start+12];a=people[start:start+12]
                assert all(v['prompt']==e.op.ids(e.tok,v['public']) for v in t)
                probe(k,[v['prompt']+w['prefix'] for v,w in zip(t,a,strict=True)],[(n,r['i'],r['observed']) for r in a])
            print('verified',k,start+12,flush=True)
        e.audit(path,True);assert all(p.grad is None for p in e.net.parameters())
    write(e.O/'done.json',dict(api=0,steps=0,sha=digest(e.O/'recheck.jsonl'),settings=digest(e.O/'settings.json'),models=m['sha']))
if __name__=='__main__':run()
