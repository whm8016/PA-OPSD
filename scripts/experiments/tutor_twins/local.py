"""Matched local NF4 readout, separate from the remote checkpoint replay."""
from pathlib import Path
import os,sys,time,subprocess as sp
from ..tutor_repair.task import read,rows,write,digest,add,status
def hidden():
    path=sys.argv[2]
    with open(path+'.worker.log','x',encoding='utf8') as h:
        env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        sys.exit(sp.run([sys.executable,'-B','-X','utf8=0','-u','-m',__spec__.name,*sys.argv[2:]],env=env,stdout=h,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW).returncode)
def run(o,bs,mode):
    import ctypes
    assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
    b=o.parent;a=b/'fit01_in';o.mkdir()
    def room(initial=False):
        state=(ctypes.c_ulonglong*8)()
        state[0]=ctypes.sizeof(state)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))
        # DWORD length+load, then physical total/free and commit total/free
        free_phys,free_commit=state[2],state[4]
        if free_phys < (7 if initial else 2)*1024**3 or free_commit < (18 if initial else 4)*1024**3:
            raise RuntimeError(('insufficient memory for local experiment',free_phys,free_commit))
    room(True)
    from .materialize import dest,pin,verified_base
    from importlib.metadata import version
    import torch,transformers,peft,bitsandbytes
    from safetensors.torch import load_file
    m=read(a/'manifest.json')
    assert all(digest(a/n)==s for n,s in m['files'].items())
    assert digest(b/'准入.md')==m['plan'] and m['steps']==m['lr']==0
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and mode in ['pilot','read']
    start=b.parent/'tutor_lineage_20261216_r1/weights01/live3'
    w=start/'adapter_model.safetensors'
    assert digest(w)==m['parent']==read(b/'binding.json')['parent']
    assert digest(start/'adapter_config.json')=='21ba033f0270e68a3be3bfd3eed1615db8af3af7c02cddd4238674f036cb99bc'
    evidence=verified_base(pin,dest)
    write(o/'config.json',dict(versions={v:version(v) for v in ['torch','transformers','peft','bitsandbytes','accelerate']},cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),free=torch.cuda.mem_get_info(),base=evidence,worker=digest(__file__),input=digest(a/'manifest.json'),
        parent=digest(w),seed=42,bs=bs,mode=mode,limit=192,lr=0,steps=0,api=0,plan=digest(b/'本地复核.md')))
    print('verified base, inputs, adapter',torch.cuda.mem_get_info(),flush=True)
    transformers.set_seed(42)
    tok=transformers.AutoTokenizer.from_pretrained(dest,local_files_only=True)
    dtype=torch.bfloat16
    base=transformers.AutoModelForCausalLM.from_pretrained(dest,local_files_only=True,dtype=dtype,attn_implementation='sdpa',device_map={'':0},
        quantization_config=transformers.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
    # Same dtypes as prepare_model_for_kbit_training followed by bf16 embeddings.
    # Avoid transiently expanding the two 152064 x 3584 matrices to float32.
    emb=[base.get_input_embeddings().weight,base.get_output_embeddings().weight]
    for p in base.parameters():
        p.requires_grad_(False)
        if any(p is e for e in emb):assert p.dtype==dtype
        elif p.dtype in [torch.bfloat16,torch.float16]:p.data=p.data.float()
    base.config.use_cache=False
    net=peft.PeftModel.from_pretrained(base,start,is_trainable=False,local_files_only=True)
    net.eval();net.requires_grad_(False)
    # The FFN acts on each position independently. Tile prompt positions only.
    def tiled(fn):
        def fun(x):
            if x.size(1)<=80:return fn(x)
            return torch.cat([fn(u) for u in x.split(80,dim=1)],dim=1)
        return fun
    for block in net.get_base_model().model.layers:block.mlp.forward=tiled(block.mlp.forward)
    def audit():
        state=load_file(str(w))
        assert len(state)==392
        for name,p in net.named_parameters():
            assert p.is_cuda and p.grad is None and not p.requires_grad
            if '.lora_' in name:
                assert p.dtype==torch.float32
                assert torch.equal(p.cpu(),state.pop(name.replace('.default.','.')))
        assert not state and net.generation_config.repetition_penalty==1.05
        mods=[x for x in net.modules() if hasattr(x,'lora_A') and 'default' in x.lora_A]
        assert len(mods)==196 and all(x.scaling['default']==2 for x in mods)
        fs=[x for x in net.modules() if isinstance(x,bitsandbytes.nn.Linear4bit)]
        assert len(fs)==196 and all(x.weight.quant_state.quant_type=='nf4' and x.weight.quant_state.nested for x in fs)
    audit()
    torch.cuda.empty_cache()
    print('model loaded',torch.cuda.mem_get_info(),flush=True)
    @torch.no_grad()
    def infer(name,ts):
        out=[]
        for off in range(0,len(ts),bs):
            room()
            batch=ts[off:off+bs]
            prompts=[tok.encode(tok.apply_chat_template(t['public'],tokenize=False,add_generation_prompt=True),add_special_tokens=False) for t in batch]
            assert prompts==[t['prompt'] for t in batch]
            width=max(map(len,prompts))
            x=torch.full((len(batch),width),tok.eos_token_id,dtype=torch.long,device='cuda')
            mask=torch.zeros_like(x)
            for j,pr in enumerate(prompts):
                x[j,-len(pr):]=x.new_tensor(pr);mask[j,-len(pr):]=1
            with torch.autocast('cuda',dtype=dtype):
                # Exact left-padding positions, including during tiled prefill.
                cache=transformers.DynamicCache(config=net.config)
                pos=(mask.cumsum(-1)-1).masked_fill(mask==0,1)
                for lo in range(0,width-1,128):
                    stop=min(lo+128,width-1)
                    net.get_base_model().model(input_ids=x[:,lo:stop],attention_mask=mask[:,:stop],position_ids=pos[:,lo:stop],
                        past_key_values=cache,cache_position=torch.arange(lo,stop,device=x.device),use_cache=True)
                    assert cache.get_seq_length()==stop
                torch.cuda.empty_cache()
                first=[]
                def check_first(mod,args,kw):
                    if not first:
                        assert torch.equal(kw['input_ids'],x[:,-1:])
                        assert torch.equal(kw['position_ids'],pos[:,-1:])
                        assert torch.equal(kw['attention_mask'],mask)
                        first.append(kw['past_key_values'].get_seq_length())
                hook=net.get_base_model().register_forward_pre_hook(check_first,with_kwargs=True)
                ids=net.generate(x,attention_mask=mask,max_new_tokens=192,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True,past_key_values=cache)
                hook.remove()
                assert first==[width-1]
                del cache
                torch.cuda.empty_cache()
            stops=net.generation_config.eos_token_id
            assert set(stops)=={151645,151643}
            for t,s in zip(batch,ids[:,width:].tolist(),strict=True):
                s=s[:next((j+1 for j,w in enumerate(s) if w in stops),len(s))]
                y=tok.decode(s,skip_special_tokens=True)
                v=dict(id=t['id'],prompt=t['prompt'],prediction=t['prediction'],tokens=s,content=y,**status(t,y))
                add(o/(name+'.jsonl'),v);out.append(s)
            print(name,len(out),time.time(),torch.cuda.mem_get_info(),flush=True)
        return out
    replay=rows(a/'replay.jsonl')
    x=infer('replay',replay)
    agreement=[dict(i=t['i'],equal=y==t['expected'],prefix=next((j for j,(v,w) in enumerate(zip(y,t['expected'])) if v!=w),min(len(y),len(t['expected'])))) for t,y in zip(replay,x,strict=True)]
    write(o/'remote.json',agreement);print('remote matches',sum(v['equal'] for v in agreement),flush=True)
    if mode=='pilot':
        assert x==infer('repeat',replay)
    else:
        proof=read(b/'pilot_ok.json')
        assert proof['bs']==bs and proof['code']==digest(__file__)
        assert x==[v['tokens'] for v in rows(b/proof['name']/'replay.jsonl')]
        for k in m['arms']:infer(k,rows(a/(k+'.jsonl')))
    audit()
    write(o/'done.json',dict(steps=0,api=0,bs=bs,peak=torch.cuda.max_memory_allocated(),sha={p.name:digest(p) for p in o.iterdir()}))
if __name__=='__main__':
    if sys.argv[1]=='hidden':hidden()
    else:run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
