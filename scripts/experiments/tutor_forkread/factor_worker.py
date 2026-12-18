import engine as e
from task import read,write,digest,rows,add,Path
import sys,torch
@torch.no_grad()
def run():
    m=read(e.D/'manifest.json');r=read(e.D/'math.json');ts=rows(e.D/'factor.jsonl')
    assert m['stage']==sys.argv[1] and m['code']['worker.py']==digest(__file__) and digest('plan.md')==m['plan']
    assert all(digest(e.D/f)==h for f,h in m['files'].items())
    assert [x['mask'] for x in ts]==list(range(33))
    e.load()
    assert all(t['prompt']==e.op.ids(e.tok,t['public']) and t['public'][1:]==ts[0]['public'][1:] for t in ts)
    for net in m['models']:
        path=e.START if net=='parent' else Path('../../tutor_admit_20261217_r1/cycle03/result')/net
        assert digest(path/'adapter_model.safetensors')==m['sha'][net]
        e.restore(path)
        for i in range(0,33,8):
            batch=ts[i:i+8]
            x,mask=e.pack([t['prompt']+r['prefix'] for t in batch])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=e.net.generate(x,attention_mask=mask,max_new_tokens=8,do_sample=False,pad_token_id=e.tok.eos_token_id,
                    use_cache=True,return_dict_in_generate=True,output_scores=True,output_logits=True)
            for j,t in enumerate(batch):
                suffix=y.sequences[j,x.shape[1]:].tolist()
                data=dict(net=net,mask=t['mask'],suffix=suffix,text=e.tok.decode(suffix,skip_special_tokens=True))
                for k,l in [('raw',y.logits),('proc',y.scores)]:
                    z=l[0][j].float();p=z.softmax(-1)
                    a=m['subjects']['x'];c=m['subjects']['1']
                    data[k]=dict(odds=float(z[a]-z[c]),px=float(p[a]),p1=float(p[c]),best=int(z.argmax()))
                assert data['proc']['best']==suffix[0]
                add(e.O/'effects.jsonl',data)
        e.audit(path,True)
        assert not e.net.training and not torch.is_grad_enabled() and all(p.grad is None for p in e.net.parameters())
        print('verified',net,flush=True)
    write(e.O/'done.json',dict(sha=digest(e.O/'effects.jsonl'),steps=0,api=0,models=m['sha'],penalty=e.net.generation_config.repetition_penalty))
if __name__=='__main__':run()
