"""BUPT. Apply fixed training offsets or the matched scale to all answer positions."""
from pathlib import Path
import torch,sys
from transformers import AutoTokenizer
from safetensors.torch import load_file,save_file
from ..tutor_replay.fit import sha,read,write
from ..study_cards.grounded_opd.order_readout import emit
from ..study_cards.plan_a.train import op
from ..action_distillation.mlp import reduce_mlp_peak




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
    assert not any(p.requires_grad for p in model.parameters())
    z=load_file(weights/'adapter_model.safetensors')
    for n,t in model.named_parameters():
        if '.prior.' in n:assert torch.equal(t.cpu(),z.pop(n.replace('.prior.','.')))
    assert not z
    panel=op.data.read_jsonl(Path('inputs/dev.jsonl'))
    prior=op.data.read_jsonl(base/'generate/responses.jsonl')
    for r,o in zip(panel,prior,strict=True):
        assert r['id']==o['id'] and r['prediction']==o['prediction'] and op.ids(tok,r['public'])==o['prompt']
    result=Path('../tutor_replay_20261216_r1/formal')
    receipt=read(result/'receipt.json')
    assert receipt['n']==140 and receipt['steps']==33 and receipt['cfg']['adapter']==cfg['hashes']['joint42']
    assert sha(result/'receipt.json')=='f7cc1b13d455463609fd7aea50ada46893915ce48fa4cedfbd33144424815be6'
    assert model.generation_config.repetition_penalty==1.05
    f=result/'1216_live.safetensors'
    assert sha(f)==receipt['hashes'][f.name]
    w=load_file(f,device='cuda:0')
    adj=load_file('cal.safetensors',device='cuda:0')
    assert adj['cal'].numel()==380 and 0<adj['scale'].item()<1
    assert len(prior)==len(panel)==140
    target=Path('smoke' if small else 'full')
    target.mkdir()
    meta=dict(model=revision,sha=sha(result/'receipt.json'),weight=sha(f),lock=lock,updates=0,repetition_penalty=1.05,seed=1216,batch=4,max_tokens=192,greedy=True)
    if not small:assert read(Path('smoke/verified.json'))['meta']==meta
    for k in (['live','cal','scale'] if small else ['cal','scale']):
        def hook(module,inputs,output):
            h=inputs[0].float()
            z=output.float()
            h=h/h.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8)
            shift=((h@w['A'])@w['B']).float()
            if k=='cal':shift=shift+adj['cal'].float()
            if k=='scale':shift=shift*adj['scale'].float()
            z[...,w['vocab']]+=shift
            return z
        handle=model.get_output_embeddings().register_forward_hook(hook)
        try:
            arr=emit(model,tok,panel[:4] if small else panel,target/(k+'.jsonl'))
        finally:handle.remove()
        if k=='live':
            assert sha(result/'live.jsonl')==receipt['hashes']['live.jsonl']
            assert arr==op.data.read_jsonl(result/'live.jsonl')[:4]
        if not small:assert arr[:4]==op.data.read_jsonl(Path('smoke')/(k+'.jsonl'))
        assert not any(p.requires_grad for p in model.parameters())
    z=load_file(weights/'adapter_model.safetensors')
    for n,t in model.named_parameters():
        if '.prior.' in n:assert torch.equal(t.cpu(),z.pop(n.replace('.prior.','.')))
    assert not z and all(sha(Path(k))==v for k,v in lock.items())
    write(target/'verified.json',dict(meta=meta,n=4 if small else 140,hashes={f.name:sha(f) for f in target.iterdir()}))
if __name__=='__main__':
    assert sys.argv[2] in ('smoke','full') and __debug__
    run(Path(sys.argv[1]),sys.argv[2]=='smoke')
