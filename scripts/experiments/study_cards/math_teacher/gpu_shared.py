"""Shared GPU checks. One fixed base, one active adapter and, for training only, its independent snapshot."""
import json
from pathlib import Path
import hashlib
import time
import traceback
import sys
from gpu import save,digest,verify_base,load,read

def append(p,r):
    with p.open("a",encoding="utf8") as fp:
        print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=fp)

def parameters(net,adapter):
    return {n:p for n,p in net.named_parameters() if ".lora_" in n and "."+adapter+"." in n}

def signature(net,adapter="default"):
    h=hashlib.sha256()
    state=parameters(net,adapter)
    assert len(state)==392
    for name,p in sorted(state.items()):
        h.update(name.replace("."+adapter+".",".default.").encode())
        h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def fixed_versions(net):
    return {k:(p.data_ptr(),p._version) for k,p in net.named_parameters() if ".lora_" not in k}

def check_model(net,expected,base_state,train):
    assert net.active_adapter=="default" and base_state==fixed_versions(net)
    for name,p in net.named_parameters():
        intended=train and ".lora_" in name and ".default." in name
        assert p.requires_grad==intended and p.is_cuda
        if not intended:
            assert p.grad is None,name
    which="snapshot" if train else "default"
    value=signature(net,which)
    assert value==expected
    return value

def initialize(root,base,adapter,train=False):
    import torch
    import peft
    import transformers
    from safetensors.torch import load_file
    pin=load("bind.json")
    assert __debug__ and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    assert all(digest(k)==v for k,v in pin["files"].items())
    assert pin["parent"]=={n:digest(adapter/n) for n in pin["parent"]}
    assert verify_base(base,load("pin.json"))==pin["base"]
    transformers.set_seed(pin["seed"])
    tok=transformers.AutoTokenizer.from_pretrained(str(base),local_files_only=True)
    bare=transformers.AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,dtype=torch.bfloat16,
                                             device_map={"":0},attn_implementation="sdpa")
    net=peft.PeftModel.from_pretrained(bare,str(adapter),local_files_only=True,is_trainable=train)
    if train:
        net.load_adapter(str(adapter),adapter_name="snapshot",is_trainable=False,local_files_only=True)
        net.set_adapter("default")
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        net.enable_input_require_grads()
        assert net.is_gradient_checkpointing
    else:
        net.requires_grad_(False)
    net.eval()
    start=load_file(str(adapter/"adapter_model.safetensors"))
    assert len(start)==392
    if train:
        # A second load via PEFT may first cast to the base dtype. Verify the actual
        # values and reload both floating point adapters directly from the signed source.
        report={}
        with torch.no_grad():
            for slot in ("default","snapshot"):
                entries=parameters(net,slot)
                assert len(entries)==392
                pre=[];types=set()
                for name,param in entries.items():
                    src=start[name.replace("."+slot+".",".")]
                    types.add((str(param.dtype),str(src.dtype)))
                    pre.append((param.detach().float().cpu()-src.float()).abs().max().item())
                report[slot]=dict(dtypes=sorted(types),mismatched=sum(x!=0 for x in pre),max_diff=max(pre))
                assert slot!="default" or max(pre)==0
            for mod in net.modules():
                if hasattr(mod,"lora_A") and "default" in mod.lora_A:
                    for kind in ("lora_A","lora_B"):
                        for slot in ("default","snapshot"):
                            getattr(mod,kind)[slot].float()
            for slot in ("default","snapshot"):
                for name,param in parameters(net,slot).items():
                    src=start[name.replace("."+slot+".",".")]
                    assert param.dtype==torch.float and not param.grad
                    param.copy_(src)
                    assert torch.equal(param.detach().cpu(),src)
        save(root/"load_check.json",report)
        print("adapter source precheck",report,flush=True)
    for name,p in parameters(net,"default").items():
        assert torch.equal(p.cpu().detach(),start.pop(name.replace(".default.",".")))
    assert not start
    drops=[]
    for m in net.modules():
        if isinstance(m,torch.nn.Dropout):
            drops.append(m.p)
            m.p=0.0
    active=[m for m in net.modules() if hasattr(m,"lora_A") and "default" in m.lora_A]
    assert len(active)==196 and all(not m.disable_adapters and m.scaling["default"]==2 for m in active)
    if train:
        for m in active:
            for k in ("lora_A","lora_B"):
                a,b=[getattr(m,k)[v].weight for v in ("default","snapshot")]
                assert a.data_ptr()!=b.data_ptr(), "tensor alias"
                assert torch.equal(a,b), "teacher value"
                assert a.dtype==b.dtype==torch.float, "master precision"
                assert m.scaling["snapshot"]==2
    static=fixed_versions(net)
    assert signature(net)==pin["snapshot"]==check_model(net,pin["snapshot"],static,train)
    stops=net.generation_config.eos_token_id
    stop=stops if isinstance(stops,list) else [stops]
    assert tok.eos_token_id in stop and 151645 in stop
    cfg=dict(stage=pin["stage"],api=0,seed=pin["seed"],torch=torch.__version__,peft=peft.__version__,
           transformers=transformers.__version__,device=torch.cuda.get_device_name(),parent=pin["parent"],
           dtype="bf16",attention="sdpa",sha=digest("bind.json"),snapshot=pin["snapshot"],stops=stop,
           pre_dropout=sorted(set(drops)),dropout=0,trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
           modules=196,adapter_tensors=392,training=train,checkpoint=bool(net.is_gradient_checkpointing),
           gen=net.generation_config.to_dict())
    save(root/"config.json",cfg)
    print("checked weights",cfg["snapshot"],"trainable",cfg["trainable"],flush=True)
    return net,tok,pin,cfg,static

def execute(run):
    root=Path("result")
    root.mkdir()
    start=time.time()
    save(root/"status.json",dict(status="running",start=start))
    try:
        run(root,Path(sys.argv[1]),Path(sys.argv[2]))
    except BaseException:
        save(root/"status.json",dict(status="failed",start=start,finish=time.time(),error=traceback.format_exc()))
        raise
    save(root/"status.json",dict(status="done",start=start,finish=time.time()))
