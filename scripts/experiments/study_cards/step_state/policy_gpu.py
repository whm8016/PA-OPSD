"""Remote policy: one autoregressive three-way decision at each of three steps."""
import time,sys,json
from pathlib import Path
import torch,transformers,peft
from gpu import load,read,save,digest,verify_base

SETS=((16,17,18),(15,16,17),(15,16,17))
def append(path,x):
    with path.open("a",encoding='utf8') as f: print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f)

def initialize(path,base):
    spec=load("bind.json")
    assert __debug__ and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    assert all(digest(k)==v for k,v in spec['files'].items())
    assert verify_base(base,load('pin.json'))==spec['base']
    torch.use_deterministic_algorithms(True)
    transformers.set_seed(spec['seed'])
    tok=transformers.AutoTokenizer.from_pretrained(str(base),local_files_only=True)
    assert tok('0123',add_special_tokens=False).input_ids==[15,16,17,18]
    bare=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,dtype=torch.bfloat16,
                                             device_map={"":0},attn_implementation="sdpa")
    bare.requires_grad_(False)
    bare.eval()
    config=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
               peft=peft.__version__,api=0,bind=digest('bind.json'),mode=spec['mode'],
               tokens=SETS,pad=tok.pad_token_id,seed=spec['seed'],compute='BF16 SDPA')
    save(path/'config.json',config)
    print(config,flush=True)
    return bare,tok,spec

def tensors(prompts,pad):
    n=max(map(len,prompts))
    assert n<1152 and all(p for p in prompts)
    ids=torch.tensor([[pad]*(n-len(p))+p for p in prompts],device='cuda')
    mask=torch.tensor([[0]*(n-len(p))+[1]*len(p) for p in prompts],device='cuda')
    pos=(mask.cumsum(-1)-1).masked_fill(mask==0,0)
    return ids,mask,pos

@torch.no_grad()
def decide(net,tok,prompts,sample=None,check=False):
    net.eval()
    ids,mask,pos=tensors(prompts,tok.pad_token_id)
    full=ids
    past=None;given=[];logs=[]
    for j,legal in enumerate(SETS):
        out=net(input_ids=ids,attention_mask=mask,position_ids=pos,logits_to_keep=1,use_cache=True,past_key_values=past)
        past=out.past_key_values
        z=out.logits[:,-1,:].float()
        legal_scores=z[:,list(legal)]
        best=legal_scores.argmax(1) if sample is None else torch.multinomial(legal_scores.softmax(1),1,generator=sample)[:,0]
        action=torch.tensor(legal,device=z.device)[best]
        given.append(action)
        logs.append(torch.cat((legal_scores,z.softmax(1)[:,list(legal)].sum(1,keepdim=True),z.argmax(1,keepdim=True).float()),1))
        ids=action[:,None]
        pos=pos[:,-1:]+1
        mask=torch.cat((mask,torch.ones_like(ids)),dim=1)
        full=torch.cat((full,ids),dim=1)
    seq=torch.stack(given,dim=1)
    trace=torch.stack(logs,dim=1)
    return seq,trace

@torch.no_grad()
def evaluate(net,tok,tasks,file,batch=12):
    start=time.monotonic()
    for j in range(0,len(tasks),batch):
        chunk=tasks[j:j+batch]
        for r in chunk:
            if 'chat' in r:
                assert tok.apply_chat_template(r['chat'],tokenize=True,add_generation_prompt=True)==r['ids']
        p=[r['ids'] for r in chunk]
        seq,trace=decide(net,tok,p)
        for r,s,l in zip(chunk,seq.tolist(),trace.tolist(),strict=True):
            append(file,dict(i=r['i'],order=r['order'],arm=r['arm'],n=len(r['ids']),batch=j//batch,pad=max(map(len,p))-len(r['ids']),
                  tokens=s,action=tok.decode(s),trace=l))
        if j%(batch*8)==0 or j+batch>=len(tasks):
            print(file.name,min(j+batch,len(tasks)),round(time.monotonic()-start,1),flush=True)

def run():
    path=Path('result');path.mkdir()
    save(path/'status.json',dict(status='running'))
    net,tok,spec=initialize(path,Path(sys.argv[1]))
    tasks=[json.loads(s) for s in read('tasks.jsonl').splitlines()]
    assert len(tasks)==spec['n']
    assert all(set(r)=={'i','order','arm','chat','ids'} for r in tasks)
    fixed=[(p._version,p.data_ptr()) for p in net.parameters()]
    evaluate(net,tok,tasks,path/'actions.jsonl')
    assert all(not p.requires_grad and p.grad is None for p in net.parameters())
    assert fixed==[(p._version,p.data_ptr()) for p in net.parameters()]
    save(path/'done.json',dict(n=len(tasks),base=spec['base'],updates=0,api=0,peak=torch.cuda.max_memory_allocated()))
    save(path/'status.json',dict(status='done'))

if __name__=='__main__':run()
