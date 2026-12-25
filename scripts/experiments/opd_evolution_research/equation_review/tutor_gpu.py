"""Real public tutoring response, frozen deployed reader. No gold, no score request."""
import hashlib,json,sys,tarfile,traceback
from pathlib import Path
from gpu import digest,load,save,read

def run(out):
    s=load('bind.json')
    assert s['api']==0 and all(digest(k)==v for k,v in s['files'].items())
    found={}
    with tarfile.open('reader.tar') as archive:
        for m in archive:
            path=Path(m.name)
            assert m.isfile() and path.as_posix() in s['engine'] and m.name not in found
            assert (m.name.startswith('scripts/') and m.name.endswith('.py')) or m.name in (
                'pin/base_verification.json','data_collator.py','opsd_trainer.py','pa_opsd_collator.py')
            assert not path.is_absolute() and '..' not in path.parts
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as fp:fp.write(archive.extractfile(m).read())
            found[m.name]=digest(path)
    assert found==s['engine']
    assert load('pin/base_verification.json')['verified']==s['base']
    from scripts.experiments.study_cards.grounded_opd.order_readout import emit
    from scripts.experiments.study_cards.plan_a.train import data,op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from transformers import AutoTokenizer
    import torch,transformers,peft
    from safetensors.torch import load_file
    assert torch.cuda.device_count()==1
    torch.manual_seed(s['seed'])
    base=Path(sys.argv[1])
    baseid=op.verified_base(Path('pin'),base)['base_revision']
    assert baseid=='a09a35458c702b33eeacc393d103063234e8bc28'
    anchor=Path.home()/'opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform'
    path=anchor/'adapter/adapter_model.safetensors'
    raw=anchor/'generate/responses.jsonl'
    assert digest(path)==s['adapter']==load(anchor/'generate/config.json')['adapter_sha256']
    assert digest(path.parent/'adapter_config.json')==s['cfg'] and digest(raw)==s['old']
    prior=data.read_jsonl(raw)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    for a,b in zip(s['replay'],prior[:4],strict=True):
        assert a['id']==b['id'] and a['prediction']==b['prediction'] and op.ids(tok,a['public'])==b['prompt']
    model=op.baseline.new_student(base)
    reduce_mlp_peak(model,training_only=True)
    model.load_adapter(str(path.parent),adapter_name='test')
    model.set_adapter('test')
    weights=load_file(str(path));n=len(weights)
    for k,t in model.named_parameters():
        if '.test.' in k:assert torch.equal(t.cpu(),weights.pop(k.replace('.test.','.')))
    assert n>0 and not weights and model.active_adapter=='test'
    model.requires_grad_(False);model.eval()
    before=[(p._version,p.data_ptr()) for p in model.parameters()]
    assert not any(p.requires_grad for p in model.parameters())
    save(out/'config.json',dict(revision=baseid,adapter=s['adapter'],loaded=n,bind=digest('bind.json'),
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
                peft=peft.__version__,updates=0,api=0,training=model.training))
    assert emit(model,tok,s['replay'],out/'replay.jsonl')==prior[:4]
    tasks=data.read_jsonl(Path('tasks.jsonl'))
    assert len(tasks)==s['n']
    dummy=s['dummy'];width=len(dummy['prompt']);all_rows=[]
    assert dummy['id']=='__padding__'
    for t in tasks+[dummy]:
        assert op.ids(tok,t['public'])==t['prompt'] and len(t['prompt'])<=width
    for j in range(0,len(tasks),3):
        a=tasks[j:j+3]
        all_rows.extend(a+[dummy]*(4-len(a)))
    result=emit(model,tok,all_rows,out/'samples.jsonl')
    assert [t['id'] for t in result]==[t['id'] for t in all_rows]
    assert before==[(p._version,p.data_ptr()) for p in model.parameters()]
    assert not any(p.grad is not None or p.requires_grad for p in model.parameters())
    save(out/'done.json',dict(base=s['base'],api=0,updates=0,emitted=len(result),n=len(tasks),
              width=width,peak=torch.cuda.max_memory_allocated(),replayed=4,adapter=digest(path)))

if __name__=='__main__':
    out=Path('result');out.mkdir()
    save(out/'status.json',dict(status='running'))
    try:
        run(out)
        save(out/'status.json',dict(status='done'))
    except BaseException:
        save(out/'status.json',dict(status='failed',error=traceback.format_exc()))
        raise
