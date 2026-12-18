"""Suppress just one *learned* logit delta while writing a bracketed identifier."""
from pathlib import Path
import sys,torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
from ..tutor_replay.fit import sha,read,write
from ..tutor_replay.joint import residual
from ..study_cards.grounded_opd.order_readout import emit
from ..study_cards.plan_a.train import op
from ..action_distillation.mlp import reduce_mlp_peak
from .penalty import penalize

def advance(active,ids,opening,decimal):
    return opening[ids] | (active & decimal[ids])

class Guard:
    def __init__(self,tok,model,ads,digit):
        self.apply=residual(ads)
        self.digit=tok.convert_tokens_to_ids(digit)
        self.v=ads['vocab']
        self.n=model.get_output_embeddings().out_features
        assert self.digit in self.v.tolist() and model.generation_config.repetition_penalty==1.05
        self.opening=torch.zeros(self.n,dtype=torch.bool,device=self.v.device)
        self.decimal=torch.zeros_like(self.opening)
        ids=tok.get_vocab()
        self.opening[[k for token,k in ids.items() if token.endswith('[')]]=True
        self.decimal[[ids[str(i)] for i in range(10)]]=True
        assert all(tok.encode(str(i),add_special_tokens=False)==[ids[str(i)]] for i in range(10))
        self.hist=[]

    def before(self,m,args,kw):
        ids=kw.get('input_ids')
        if ids is None:ids=args[0]
        if ids.shape[1]>1:
            self.state=torch.zeros(len(ids),device=ids.device,dtype=torch.bool)
            self.seen=torch.zeros(len(ids),self.n,device=ids.device,dtype=torch.bool)
            self.hist.append([])
        else:
            self.state=advance(self.state,ids[:,0],self.opening,self.decimal)
        self.seen.scatter_(1,ids,True)

    def after(self,m,inputs,output):
        assert output.shape[1]==1
        old=output[:,0,self.digit].float().clone()
        z=self.apply(m,inputs,output)
        live=z[:,0,self.digit].clone()
        pre=penalize(z[:,0],self.seen).argmax(1)
        z[:,0,self.digit]=torch.where(self.state,old,live)
        post=penalize(z[:,0],self.seen).argmax(1)
        self.hist[-1].append(torch.stack([self.state,old,live,pre,post],dim=1))
        return z

    def export(self,arr):
        assert len(self.hist)*4==len(arr)
        decisions=[]
        for off,hist in enumerate(self.hist):
            z=torch.stack(hist,1).cpu().tolist()
            for j,seq in enumerate(z):
                k=off*4+j
                tokens=arr[k]['tokens']
                assert [int(x[4]) for x in seq[:len(tokens)]]==tokens
                events=[[t,float(x[1]),float(x[2]),int(x[3]),int(x[4])] for t,x in enumerate(seq[:len(tokens)]) if x[0]]
                decisions.append(dict(j=k+1,digit=self.digit,n=len(tokens),events=events))
        return decisions

def run(loc,small):
    torch.set_num_threads(3)
    cfg=read(Path('inputs/cfg.json'));lock=read(Path('plus.json'))
    assert all(sha(Path(k))==v for k,v in lock.items())
    revision=op.verified_base(Path('pin'),loc)['base_revision']
    assert revision=='a09a35458c702b33eeacc393d103063234e8bc28'
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True)
    model=op.baseline.new_student(loc)
    reduce_mlp_peak(model,training_only=True)
    base=Path('..')/cfg['paths']['joint42']
    weights=base/'adapter'
    assert sha(weights/'adapter_model.safetensors')==cfg['hashes']['joint42']
    model.load_adapter(str(weights),adapter_name='prior')
    model.set_adapter('prior')
    model.eval().requires_grad_(False)
    def check():
        assert not any(p.requires_grad for p in model.parameters())
        z=load_file(weights/'adapter_model.safetensors')
        for n,t in model.named_parameters():
            if '.prior.' in n:assert torch.equal(t.cpu(),z.pop(n.replace('.prior.','.')))
        assert not z
    check()
    panel=op.data.read_jsonl(Path('inputs/dev.jsonl'))
    prior=op.data.read_jsonl(base/'generate/responses.jsonl')
    for r,o in zip(panel,prior,strict=True):
        assert r['id']==o['id'] and r['prediction']==o['prediction'] and op.ids(tok,r['public'])==o['prompt']
    result=Path('../tutor_replay_20261216_r1/formal')
    receipt=read(result/'receipt.json')
    assert receipt['n']==140 and receipt['steps']==33 and receipt['cfg']['adapter']==cfg['hashes']['joint42']
    f=result/'1216_live.safetensors'
    assert sha(f)==receipt['hashes'][f.name]
    ads=load_file(f,device='cuda:0')
    target=Path('smoke' if small else 'full');target.mkdir()
    meta=dict(model=revision,sha=sha(result/'receipt.json'),weight=sha(f),lock=lock,updates=0,repetition_penalty=1.05,seed=1216,batch=4,max_tokens=192,greedy=True)
    if not small:assert read(Path('smoke/verified.json'))['meta']==meta
    for digit in ['7','8']:
        g=Guard(tok,model,ads,digit)
        # PEFT delegates generate() to the underlying causal model.
        a=model.get_base_model().register_forward_pre_hook(g.before,with_kwargs=True)
        b=model.get_output_embeddings().register_forward_hook(g.after)
        try:
            name='skip'+digit
            arr=emit(model,tok,panel[:4] if small else panel,target/(name+'.jsonl'))
            events=g.export(arr)
            write(target/(name+'.json'),events)
            if not small:
                assert arr[:4]==op.data.read_jsonl(Path('smoke')/(name+'.jsonl'))
                assert events[:4]==read(Path('smoke')/(name+'.json'))
        finally:a.remove();b.remove()
        check()
    write(target/'verified.json',dict(meta=meta,n=4 if small else 140,hashes={f.name:sha(f) for f in target.iterdir()}))
if __name__=='__main__':
    assert sys.argv[2] in ('smoke','full') and __debug__
    run(Path(sys.argv[1]),sys.argv[2]=='smoke')
