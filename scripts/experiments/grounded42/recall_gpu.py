"""Load each archived LoRA once. Public prompts only. No optimizer, API or labels."""
import json,os,time
from collections import defaultdict
from pathlib import Path
import torch
from safetensors.torch import save_file
from peft import set_peft_model_state_dict
import boot as b

def validate(data):
    ids=lambda v:b.tok.encode(v,add_special_tokens=False)
    names={'say':['对','错'],'record':['正确','错误']}
    for x in data:
        assert set(x)=={'i','prompts','encoded','tasks'}
        for k,msg in x['prompts'].items():
            assert b.tr.op.ids(b.tok,msg)==x['encoded'][k]
            assert '教师备课' not in msg[-1]['content']
        for t in x['tasks']:
            assert 'target' not in t and ids(t['lead'])==t['prefix']
            for name,token in zip(names[t['mode']],t['candidates'],strict=True):
                assert ids(name)==[token] and ids(t['lead']+name)==t['prefix']+[token]

@torch.inference_mode()
def score(x,arm,proof):
    rows=[None]*len(x['tasks']);batch=defaultdict(list)
    for i,t in enumerate(x['tasks']):
        p=x['encoded'][t['s']]+t['prefix']
        assert len(p)<32768
        batch[len(p)].append((i,t,p))
    for length,items in batch.items():
        # No padding. A real and flipped input have the same shape and the same suffix.
        tokens=torch.tensor([z[2] for z in items],device=next(b.net.parameters()).device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=b.net(input_ids=tokens,logits_to_keep=1,use_cache=False).logits[:,0]
        assert logits.shape==(len(items),152064) and torch.isfinite(logits).all() and not logits.requires_grad
        for (i,t,p),g in zip(items,logits,strict=True):
            v=g.float()
            rec=dict(j=t['j'],s=t['s'],mode=t['mode'],candidates=t['candidates'],index=length-1,
                     logit=v[t['candidates']].tolist(),logz=v.logsumexp(0).item())
            if x['i']<=4 and i==0:
                proof[arm+'_'+str(x['i'])]=g.detach().cpu().contiguous().clone()
                # The scored word must be excluded from the model's conditioning prefix.
                one,two=[b.tr.op.logits(b.net,p,[w])[0] for w in t['candidates']]
                assert torch.equal(one,two)
                rec['singleton_delta']=(one.float()-v).abs().max().item()
                rec['single_values']=one.float()[t['candidates']].tolist()
            rows[i]=rec
    assert all(rows)
    return dict(i=x['i'],scores=rows,weights=b.cfg['versions'][arm]['weights'])

def main():
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and os.environ['PYTHONHASHSEED']=='0'
    torch.use_deterministic_algorithms(True)
    start=time.time()
    data=b.read('public')
    assert len(data)==(4 if b.cfg['smoke'] else 140)
    validate(data)
    proof={};count=0
    for arm,v in b.cfg['versions'].items():
        path=(Path.home()/v['remote']).resolve()
        assert path.is_relative_to((Path.home()/'opsd-bupt/runs').resolve())
        assert b.sha(path/'adapter_model.safetensors')==v['weights']
        assert b.sha(path/'adapter_config.json')==v['config']
        b.initial=b.warm.weights(path)
        assert len(b.initial)==392
        set_peft_model_state_dict(b.net,b.initial,adapter_name='default')
        b.net.eval()
        b.audit(True)
        for x in data:
            res=score(x,arm,proof)
            count+=len(res['scores'])
            b.tr.append(b.out/(arm+'.jsonl'),res)
            if x['i']%20==0 or b.cfg['smoke']:print(arm,x['i'],count,round(time.time()-start,2),flush=True)
        b.audit(True)
        assert all(z.grad is None for z in b.net.parameters())
    b.warm.audit(b.net,b.teacher,initial=False)
    save_file(proof,b.out/'anchor.safetensors')
    out=dict(versions=b.cfg['versions'],teacher=b.cfg['teacher'],frozen=True,n=len(data),rows=count,gradients=0,
             updates=0,deterministic=torch.are_deterministic_algorithms_enabled(),seconds=time.time()-start,
             torch=torch.__version__,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    (b.out/'done.json').write_text(json.dumps(out,allow_nan=False))
main()
