"""Frozen inference only. Stream immutable NF4 codes and BF16 vocabulary weights."""
from pathlib import Path
import mmap,torch,os,hashlib,warnings
from .stream import Shard
from .materialize import dest
from ..tutor_repair.task import read,write
import bitsandbytes as bnb
from accelerate import init_empty_weights
from transformers import AutoConfig,AutoModelForCausalLM,GenerationConfig
def mapped(path,dt,shape,offset=0):
    with path.open('rb') as f:
        mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='The given buffer is not writable')
        return torch.frombuffer(mm,dtype=dt,offset=offset,count=__import__('math').prod(shape)).reshape(shape)
def embed(weight):
    def f(ids):
        return torch.nn.functional.embedding(ids.cpu(),weight).to(ids.device)
    return f
def head(weight):
    def f(x):
        assert x.shape[-2]==1
        return torch.cat([torch.nn.functional.linear(x,w.to(x.device)) for w in weight.split(8192)],dim=-1)
    return f
def hooks(layer,view):
    def before(mod,args):
        assert mod.weight.data.numel()==0
        mod.weight.data=view.to('cuda')
    def after(mod,args,out):
        mod.weight.data=mod.weight.data.new_empty(0)
    layer.register_forward_pre_hook(before)
    layer.register_forward_hook(after)
def load(o,keep):
    assert not torch.is_grad_enabled()
    dtype=torch.bfloat16
    conf=AutoConfig.from_pretrained(dest,local_files_only=True)
    with init_empty_weights():
        model=AutoModelForCausalLM.from_config(conf,dtype=dtype,attn_implementation='sdpa')
    model.generation_config=GenerationConfig.from_pretrained(dest,local_files_only=True)
    model.is_loaded_in_4bit=True;model.is_quantized=True;model.config.use_cache=False
    index=read(dest/'model.safetensors.index.json')['weight_map']
    layers=dict(model.named_modules())
    todo=dict(model.named_parameters())
    assert todo.keys()==index.keys() and len(todo)==339
    cache=Path('.codex_tmp')/'twins-cu128-nf4'/'pilot04'
    cache.mkdir(parents=True,exist_ok=True)
    codes={};resident=0
    for j,(k,fn) in enumerate(index.items()):
        path=dest/fn;src=Shard(path,'pt',device='cuda')
        root,key=k.rsplit('.',1);layer=model.get_submodule(root)
        part=src.get_slice(k)
        shape=part.get_shape()
        assert tuple(shape)==tuple(todo[k].shape)
        if k in ('model.embed_tokens.weight','lm_head.weight'):
            offset=src.start+part.info['data_offsets'][0]
            mm=mapped(path,dtype,shape,offset)
            layer.weight=torch.nn.Parameter(torch.empty(0,dtype=dtype,device='cuda'),requires_grad=False)
            layer.forward=(embed if k.startswith('model.') else head)(mm)
        elif key=='weight' and isinstance(layer,torch.nn.Linear):
            assert layer.in_features==shape[1] and layer.out_features==shape[0]
            with torch.device('meta'):
                mod=bnb.nn.Linear4bit(shape[1],shape[0],bias=layer.bias is not None,compute_dtype=dtype,compress_statistics=True,quant_type='nf4')
            if layer.bias is not None:mod.bias=layer.bias
            raw=part[...]
            mod.weight=bnb.nn.Params4bit(raw,requires_grad=False,quant_type='nf4',compress_statistics=True,module=mod).to('cuda')
            del raw
            mod.requires_grad_(False)
            container,name=root.rsplit('.',1)
            setattr(model.get_submodule(container),name,mod)
            data=mod.weight.data
            assert data.dtype==torch.uint8 and data.is_cuda
            buf=data.cpu().numpy()
            h=hashlib.sha256(buf).hexdigest()
            codes[k]=h
            if resident+data.numel()<=keep*1024*1024:
                resident+=data.numel()
            else:
                target=cache/(k+'.u8')
                if not target.exists():
                    with target.open('xb') as f:f.write(buf)
                assert target.stat().st_size==data.numel()
                view=mapped(target,torch.uint8,data.shape)
                assert hashlib.sha256(view.numpy()).hexdigest()==h
                hooks(mod,view)
                mod.weight.data=data.new_empty(0)
            del data,buf
        else:
            assert key=='bias' or root.endswith('norm')
            setattr(layer,key,torch.nn.Parameter(part[...].float(),requires_grad=False))
        if j%65==0:print('parameters',j,torch.cuda.mem_get_info(),flush=True)
    assert len(codes)==196
    model.model.rotary_emb.to('cuda')
    assert all(t.is_cuda for t in model.parameters())
    assert all(t.is_cuda for t in model.buffers())
    model.eval();model.requires_grad_(False)
    write(o/'codes.json',dict(weights=codes,resident=resident))
    torch.cuda.empty_cache()
    return model
