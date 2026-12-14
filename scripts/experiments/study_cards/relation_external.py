"""Strict real XES histories, no skill names, IDs, labels, or feedback leaked."""
import argparse,torch
import numpy as np
from pathlib import Path
from .relation_opd import data,e,op,ids,msg,PIN,AutoTokenizer
SHA='ae5f63ef794104ce41c7ddebe936c639a7b69f01879ee570d5ec47bd80cca5a4'
def main(out,arms,pilot,extra=False):
    out.mkdir()
    f=Path('questions.json' if extra else 'external_public.json')
    n,digest=(1099,'3097927b79b507b4f34d184fccceb5582a98028719e40d52e7fb9d154913f176') if extra else (1288,SHA)
    assert data.digest(f)==digest
    rows=data.read_json(f)
    assert len(rows)==len(set(r['pair'] for r in rows))==n
    path=Path.home()/'opsd-bupt/models/qwen2.5-7b-instruct-a09a354'
    base=op.verified_base(Path('pin'),path)
    tok=e.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=e.model=op.baseline.new_student(path)
    model.eval()
    e.root=out
    enc=lambda t:tok.encode(t,add_special_tokens=False)
    suffix=enc('\n核实两题关系后，给学生的反馈：')
    plan=[enc(w)[0] for w in 'NY'];word=[enc(w)[0] for w in ['先','还记得']]
    assert word==[60726,110511]
    prompts=[]
    for r in rows:
        assert set(r)=={'pair','c','h'} and '知识点:' not in r['c']+r['h']
        p=ids(tok,msg(r,hide=True))+enc('草稿：')
        prompts.append((r['pair'],p));e.add('prompts.jsonl',dict(pair=r['pair'],p=p))
    prompts.sort(key=lambda kv:len(kv[1]))
    e.save('config.json',dict(base=base['base_revision'],manifest=digest,code=data.digest(Path(__file__)),source=data.digest(Path(__file__).with_name('relation_opd.py')),arms=arms,batch=12,word=word,suffix=suffix,plan=plan))
    for arm in arms:
        if arm=='base':ctx=model.disable_adapter();sha=None
        else:
            from contextlib import nullcontext
            ctx=nullcontext()
            d=Path(arm)
            cfg=data.read_json(d/'config.json');rec=data.read_json(d/'receipt.json')
            sha=data.digest(d/'adapter/adapter_model.safetensors')
            assert cfg['bundle']==PIN and rec['sha']==sha and rec['reload'] and rec['steps']==75
            model.load_adapter(d/'adapter',adapter_name=arm);model.set_adapter(arm);model.eval()
        features=[]
        if arm=='base':
            def capture(_,inputs):
                features.append(inputs[0][:,-1].detach().float().cpu().numpy())
            handle=model.get_base_model().lm_head.register_forward_pre_hook(capture)
        with ctx,torch.no_grad():
            for i in range(0,len(prompts),12):
                batch=prompts[i:i+12]
                ps=[p for k,p in batch]
                e.alphabet=plan
                a=e.logits(ps).softmax(-1)[:,1]
                e.alphabet=word
                v=e.logits([p+[j]+suffix for p in ps for j in plan]).softmax(-1)[:,1].view(-1,2)
                for (key,p),f,(n,y) in zip(batch,a.tolist(),v.tolist()):
                    e.add(arm+'.jsonl',dict(pair=key,first=f,n=n,y=y,score=(1-f)*n+f*y))
                if i==0 and not pilot and not extra and arm in ('base','cross_42','plain_42'):
                    assert data.read_jsonl(out/(arm+'.jsonl'))==data.read_jsonl(Path('extpilot')/(arm+'.jsonl'))
                    if arm=='base':assert [a.shape for a in features]==[(12,3584),(24,3584)]
                if i%120==0:print(arm,i,len(prompts),flush=True)
                if pilot:break
        if arm=='base':
            handle.remove()
            hs=np.concatenate([np.concatenate([a[:,None],b.reshape(len(a),2,-1)],1) for a,b in zip(features[::2],features[1::2],strict=True)])
            assert hs.shape==(12 if pilot else len(rows),3,3584)
            np.save(out/'external_features.npy',hs)
        e.save(arm+'_receipt.json',dict(sha=sha,scores=data.digest(out/(arm+'.jsonl'))))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--extra',action='store_true')
    args=p.parse_args()
    main(args.out,args.arms,args.pilot,args.extra)
