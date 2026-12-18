"""Single student, frozen NF4 base. CPU prompt embedding lookup leaves headroom on 8 GB."""
import os, ctypes, time
from ..tutor_repair.task import read,rows,add,write,digest,status,Path
from .objective import suffix,head_logp,preference

def room(start=False):
    mem=(ctypes.c_ulonglong*8)()
    mem[0]=ctypes.sizeof(mem)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    if mem[2]<(8 if start else 3)*2**30 or mem[4]<(18 if start else 5)*2**30:
        raise RuntimeError(('local memory low',mem[2],mem[4]))

class Engine:
    def __init__(self,o,training):
        assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
        room(True)
        os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        import torch,transformers,peft,bitsandbytes
        from safetensors.torch import load_file
        from ..tutor_twins.materialize import dest,pin,verified_base
        self.o=o
        root=o.parent
        start=root.parent/'tutor_lineage_20261216_r1/weights01/live3'
        w=start/'adapter_model.safetensors'
        assert digest(w)==read(root/'binding.json')['parent']
        assert digest(start/'adapter_config.json')=='21ba033f0270e68a3be3bfd3eed1615db8af3af7c02cddd4238674f036cb99bc'
        assert torch.cuda.is_bf16_supported()
        evidence=verified_base(pin,dest)
        write(o/'config.json',dict(seed=1217,base=evidence,parent=digest(w),device=torch.cuda.get_device_name(),
            nf4=True,torch=torch.__version__,tf=transformers.__version__,peft=peft.__version__,bnb=bitsandbytes.__version__,
            plan=digest(root/'预注册.md'),source={f.name:digest(f) for f in Path(__file__).parent.glob('*.py')}))
        transformers.set_seed(1217)
        tok=self.tok=transformers.AutoTokenizer.from_pretrained(dest,local_files_only=True)
        for t in training:
            assert tok.apply_chat_template(t['public'],tokenize=True,add_generation_prompt=True)==t['prompt']
            for key,text in zip(['chosen','rejected'],t.get('texts',[]),strict=bool(t.get('texts'))):
                assert tok.decode(t[key],skip_special_tokens=True)==text
                assert t[key][-1] in (151643,151645) and not set(t[key][:-1])&{151643,151645}
                suffix(t,key)
        bf=torch.bfloat16
        base=transformers.AutoModelForCausalLM.from_pretrained(dest,local_files_only=True,dtype=bf,attn_implementation='sdpa',device_map={'':0},
            quantization_config=transformers.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=bf))
        emb,head=base.get_input_embeddings(),base.get_output_embeddings()
        assert emb.weight is not head.weight and emb.weight.dtype==head.weight.dtype==bf
        for p in base.parameters():
            p.requires_grad_(False)
            if p is not emb.weight and p is not head.weight and p.dtype in [bf,torch.float16]:p.data=p.data.float()
        emb.cpu()
        def on_gpu(x):
            return torch.nn.functional.embedding(x.cpu(),emb.weight,emb.padding_idx).to(x.device)
        emb.forward=on_gpu
        base.config.use_cache=False
        net=self.net=peft.PeftModel.from_pretrained(base,start,is_trainable=True,local_files_only=True)
        self.model=net.get_base_model().model
        self.head=head
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.params={k:p for k,p in net.named_parameters() if p.requires_grad}
        assert len(self.params)==392 and all('.lora_' in k and p.is_cuda and p.dtype==torch.float32 for k,p in self.params.items())
        mods=[m for m in net.modules() if hasattr(m,'lora_A') and 'default' in m.lora_A]
        assert len(mods)==196 and all(m.scaling['default']==2 for m in mods)
        quant=[m for m in net.modules() if isinstance(m,bitsandbytes.nn.Linear4bit)]
        assert len(quant)==196 and all(m.weight.quant_state.quant_type=='nf4' and m.weight.quant_state.nested for m in quant)
        state=load_file(str(w))
        assert all(torch.equal(p.cpu(),state.pop(k.replace('.default.','.'))) for k,p in self.params.items()) and not state
        self.versions={k:(p.data_ptr(),p._version) for k,p in net.named_parameters() if not p.requires_grad}
        self.train_mode()
        self.start=self.flat()
        torch.cuda.empty_cache()
        print('loaded',len(self.params),len(self.start),torch.cuda.mem_get_info(),flush=True)

    def train_mode(self):
        import torch
        self.net.train()
        for m in self.net.modules():
            if isinstance(m,torch.nn.Dropout):m.eval()
        assert self.model.gradient_checkpointing and self.model.training

    def frozen(self):
        return self.versions=={k:(p.data_ptr(),p._version) for k,p in self.net.named_parameters() if not p.requires_grad and p.grad is None}

    def flat(self,grad=False):
        import torch
        with torch.no_grad():
            return torch.cat([(p.grad if grad else p).detach().cpu().flatten() for p in self.params.values()])

    def put(self,flat):
        import torch
        j=0
        with torch.no_grad():
            for p in self.params.values():
                p.copy_(flat[j:j+p.numel()].reshape_as(p));j+=p.numel()
        assert j==flat.numel()
        self.net.zero_grad(set_to_none=True)

    def side(self,t,key,scale=None):
        import torch
        room()
        x,cut,y=suffix(t,key)
        grad=scale is not None
        with torch.set_grad_enabled(grad),torch.autocast('cuda',dtype=torch.bfloat16):
            hidden=self.model(input_ids=torch.tensor([x],device='cuda'),use_cache=False,return_dict=True).last_hidden_state
            h=hidden[0,cut:]
            scores,jac=head_logp(self.head,h,y,grad)
            if grad:
                delta=jac*scale
                assert torch.isfinite(delta).all() and delta[0].norm()>0 and delta[-1].norm()>0
                add(self.o/'tokens.jsonl',dict(i=t['i'],key=key,cut=cut,prefix=t['prefix'],labels=y,scale=scale,
                        first=float(delta[0].norm()),last=float(delta[-1].norm()),logp=scores.tolist()))
            score=scores.mean().item()
        if grad:h.backward(delta)
        return score

    def gap(self,t,stage):
        a=self.side(t,'chosen');b=self.side(t,'rejected')
        add(self.o/'forward.jsonl',dict(i=t['i'],stage=stage,chosen=a,rejected=b,gap=a-b))
        return a-b

    def gradient(self,t,at,ref):
        import torch
        self.net.zero_grad(set_to_none=True)
        loss,scale=preference(at,ref)
        a=self.side(t,'chosen',scale);b=self.side(t,'rejected',-scale)
        assert abs(a-b-at)<2e-4,(a-b,at)
        g=self.flat(True)
        count=sum(torch.count_nonzero(p.grad).item()>0 for p in self.params.values())
        norm=g.double().norm().item()
        assert torch.isfinite(g).all() and norm>0 and self.frozen()
        add(self.o/'grads.jsonl',dict(i=t['i'],loss=loss,scale=scale,grad=norm,nonzero=count,margin=a-b,ref=ref))
        self.net.zero_grad(set_to_none=True)
        print('gradient',t['i'],norm,count,torch.cuda.mem_get_info(),flush=True)
        return g

    def generate(self,ts,name):
        import torch
        room()
        self.net.eval()
        torch.cuda.empty_cache()
        width=max(len(t['prompt']) for t in ts)
        x=torch.full((len(ts),width),self.tok.eos_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(x)
        for j,t in enumerate(ts):
            n=len(t['prompt']);x[j,-n:]=x.new_tensor(t['prompt']);mask[j,-n:]=1
        assert self.net.generation_config.repetition_penalty==1.05
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            out=self.net.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=192,use_cache=True,pad_token_id=self.tok.eos_token_id)
        assert torch.equal(out[:,:width],x)
        for t,s in zip(ts,out[:,width:].tolist(),strict=True):
            s=s[:next((j+1 for j,v in enumerate(s) if v in (151643,151645)),len(s))]
            y=self.tok.decode(s,skip_special_tokens=True)
            add(self.o/(name+'.jsonl'),dict(i=t['i'],id=t['id'],prediction=t['prediction'],prompt=t['prompt'],tokens=s,content=y,**status(t,y)))
        self.train_mode()
        torch.cuda.empty_cache()
        print('generated',name,len(ts),time.time(),flush=True)
