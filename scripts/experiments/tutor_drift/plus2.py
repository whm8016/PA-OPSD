"""BUPT. Observe the parent greedy path and the updates, never interfere with generation."""
from pathlib import Path
import torch,sys
from transformers import AutoTokenizer
from safetensors.torch import load_file,save_file
from ..tutor_replay.fit import sha,read,write
from ..study_cards.grounded_opd.order_readout import emit
from ..study_cards.plan_a.train import op
from ..action_distillation.mlp import reduce_mlp_peak

from .penalty import observe
from ..tutor_replay.joint import residual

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
    ads={}
    for name in ['ce','fixed','live','both']:
        f=result/f'1216_{name}.safetensors'
        assert sha(f)==receipt['hashes'][f.name]
        ads[name]=load_file(f,device='cuda:0')
    target=Path('smoke' if small else 'full');target.mkdir()
    meta=dict(model=revision,sha=sha(result/'receipt.json'),lock=lock,updates=0,repetition_penalty=1.05,seed=1216,batch=4,max_tokens=192,greedy=True)
    if not small:assert read(Path('smoke/verified.json'))['meta']==meta
    observe(model,tok,panel[:4] if small else panel,prior,ads,target)
    if not small:
        for file in Path('smoke').glob('batch*'):assert sha(target/file.name)==sha(file) or (file.suffix=='.safetensors' and all(torch.equal(t,load_file(target/file.name)[k]) for k,t in load_file(file).items()))
    handle=model.get_output_embeddings().register_forward_hook(residual(ads['both']))
    try:
        new=emit(model,tok,panel[:4] if small else panel,target/'both.jsonl')
        if not small:assert new[:4]==op.data.read_jsonl(Path('smoke/both.jsonl'))
    finally:handle.remove()
    assert not any(p.requires_grad for p in model.parameters())
    write(target/'verified.json' ,dict(meta=meta,n=4 if small else 140,hashes={f.name:sha(f) for f in target.iterdir()}))
if __name__=='__main__':
    assert sys.argv[2] in ('smoke','full') and __debug__
    run(Path(sys.argv[1]),sys.argv[2]=='smoke')
