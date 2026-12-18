"""Read-only BF16 checks on pre-existing adapters. One cache per distinct public prompt."""
from pathlib import Path
import sys,os,time,resource
import torch
import torch.nn.functional as F
import peft
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from provenance import verified_base
import task
from task import digest,read,write,rows,add
from blocks import group_examples

def ids(tok,msg):
    return tok.encode(tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True),add_special_tokens=False)

def check(net,expected):
    assert not net.training and not any(p.requires_grad or p.grad is not None or p.device.type!='cpu' for p in net.parameters())
    true=peft.get_peft_model_state_dict(net,adapter_name='default')
    assert len(true)==len(expected)==392 and true.keys()==expected.keys()
    assert all(torch.equal(v,expected[k].to(v.dtype)) for k,v in true.items())

def pad(seqs,token):
    n=max(map(len,seqs))
    keys=torch.full((len(seqs),n),token,dtype=torch.long)
    mask=torch.zeros_like(keys)
    for j,seq in enumerate(seqs):
        keys[j,-len(seq):]=torch.tensor(seq)
        mask[j,-len(seq):]=1
    return keys,mask

@torch.inference_mode()
def compute(net,xs,pad_id,use_cache):
    nt=max(len(x['target']) for x in xs)
    group=[x['prefix']+(x['target']+[pad_id]*(nt-len(x['target'])))[:-1] for x in xs]
    cache=None
    if use_cache:
        head,hmask=pad([x['prompt'] for x in xs[::4]],pad_id)
        pos=(hmask.cumsum(1)-1).clamp_min(0)
        cache=net(input_ids=head,attention_mask=hmask,position_ids=pos,use_cache=True,logits_to_keep=1).past_key_values
        cache.batch_repeat_interleave(4)
        keys,tail=pad(group,pad_id)
        mask=torch.cat((hmask.repeat_interleave(4,dim=0),tail),dim=1)
    else:
        keys,mask=pad([x['prompt']+s for x,s in zip(xs,group,strict=True)],pad_id)
    pos=(mask.cumsum(1)-1).clamp_min(0)[:,-keys.size(1):]
    logits=net(input_ids=keys,attention_mask=mask,position_ids=pos,use_cache=use_cache,
             past_key_values=cache,logits_to_keep=nt).logits.float()
    assert logits.shape[:2]==(8,nt) and torch.isfinite(logits).all()
    gold,_=pad([x['target']+[-100]*(nt-len(x['target'])) for x in xs],-100)
    ce=F.cross_entropy(logits.transpose(1,2),gold,reduction='none')
    values=[row[:len(x['target'])].tolist() for row,x in zip(ce,xs,strict=True)]
    for j in range(0,len(xs),2):
        assert xs[j]['target'][0]==xs[j+1]['target'][0]
        assert abs(values[j][0]-values[j+1][0])<1e-5,(values[j],values[j+1])
    return values

def record(net,tok,b,rev,compare):
    xs=group_examples(b,'held',rev,task,tok,ids)
    assert all(x['canonical'] for x in xs)
    values=compute(net,xs,tok.eos_token_id,True)
    delta=None
    if compare:
        raw=compute(net,xs,tok.eos_token_id,False)
        delta=max(abs(i-j) for row,col in zip(raw,values,strict=True) for i,j in zip(row,col,strict=True))
        print('full_cache_delta',delta,flush=True)
        assert delta<.5,delta
    signs=[x['sign'] for x in xs[::2]]
    m=[sum(x)/len(x) for x in values]
    nll=list(zip(m[::2],m[1::2]))
    cell=[(j-i)*s for (i,j),s in zip(nll,signs)]
    return dict(key=b['key'],cur=xs[0]['cur'],m=sum(cell)/4,hits=sum(v>0 for v in cell),cell=cell,
                nll=nll,signs=signs,suffix=[x['target'] for x in xs[:2]],prefixes=[x['prefix'] for x in xs[:4:2]],
                canonical=[True]*8,prompt=[x['prompt'] for x in xs[::4]],phrase='held',rev=rev,
                delta=delta,ce=values)

def main(mode):
    assert __debug__ and mode in ['probe','full']
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available() and torch.get_num_threads()==6
    torch.set_num_interop_threads(1)
    torch.manual_seed(1216)
    out=Path('result')
    out.mkdir()
    cfg=read('input.json')
    assert digest('admit.jsonl')==cfg['data']
    base=Path.home()/'opsd-bupt/models/qwen2.5-7b-instruct-a09a354'
    pin=verified_base(Path.cwd(),base)
    assert pin['base_revision']=='a09a35458c702b33eeacc393d103063234e8bc28'
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    paths={}
    for k,s in cfg['arms'].items():
        path=Path.home()/'opsd-bupt/runs'/s['path']
        assert digest(path/'adapter_model.safetensors')==s['sha'] and digest(path/'adapter_config.json')==s['config']
        paths[k]=path
    run=dict(base=pin['base_revision'],updates=0,api=0,cuda=False,threads=6,dtype='bf16',torch=torch.__version__,
             files={p:digest(p) for p in ['cpu_read.py','input.json','task.py','blocks.py','provenance.py','base_verification.json','admit.jsonl']})
    if mode=='full':
        assert read('../cpu_probe01/result/done.json')['run']==run
    write(out/'config.json',run)
    bs=rows('admit.jsonl')
    assert len(bs)==73
    if mode=='probe':bs=bs[:2]
    print(time.strftime('%FT%T'),'load',mode,flush=True)
    base_model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    net=peft.PeftModel.from_pretrained(base_model,str(paths['start']),is_trainable=False,autocast_adapter_dtype=False)
    net.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    for k,path in paths.items():
        expected=load_file(str(path/'adapter_model.safetensors'),device='cpu')
        peft.set_peft_model_state_dict(net,expected,adapter_name='default')
        net.eval().requires_grad_(False)
        check(net,expected)
        now=time.monotonic()
        for i,b in enumerate(bs):
            for rev in [False,True]:
                r=record(net,tok,b,rev,mode=='probe' and not i and not rev)
                add(out/(k+str(int(rev))+'.jsonl'),r)
            print(time.strftime('%FT%T'),k,i+1,round(time.monotonic()-now,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        check(net,expected)
        write(out/(k+'.json'),dict(verified=392,n=len(bs),sha=cfg['arms'][k]['sha']))
    write(out/'done.json',dict(run=run,mode=mode,n=len(bs)))
if __name__=='__main__':main(sys.argv[1])
