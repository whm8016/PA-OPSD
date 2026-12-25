"""Technical-only CPU tests of the PEFT switch and causal loss with a tiny Qwen2.

The public/teacher ids and rollouts are synthetic fixtures. No scores, student cases,
actual Qwen weights or GPU operations are used here. This does not replace a GPU gate.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from . import HERE, OLD, R, dump, hidden, now, read, rows, sha


def child(tag):
    hidden()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["HF_HUB_OFFLINE"]=="1"
    import inspect
    import runpy
    import types
    import zipfile
    import torch
    import peft
    import transformers
    from unittest.mock import patch
    import ast
    from . import learn, window
    tree=ast.parse((HERE/"local_train.py").read_text("utf8"))
    header=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                and any(getattr(t,"id",None)=="HEADER" for t in n.targets))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    path=(R/tag).resolve()
    src=(OLD/"payload/learn.py").resolve()
    bound=read(OLD/"payload/bind.json")
    assert sha(src)==bound["sha"]["learn.py"]
    # Use the exact archived dependencies in a separate package search path.
    zfile=OLD/"payload/code.zip"
    assert sha(zfile)==bound["sha"]["code.zip"]
    with zipfile.ZipFile(zfile) as z:
        assert all(".." not in p and p.endswith(".py") and not p.startswith("/") for p in z.namelist())
        z.extractall(path/"tree")
    root=path/"tree/scripts/experiments"
    assert not any(k.startswith("scripts.experiments.study_cards") for k in sys.modules)
    sys.modules["scripts.experiments"].__path__=[str(root),*sys.modules["scripts.experiments"].__path__]
    upstream=types.ModuleType("original")
    upstream.__dict__.update(runpy.run_path(str(src)))
    assert Path(upstream.tr.__file__).resolve().is_relative_to(root)
    print("offline",torch.__version__,transformers.__version__,peft.__version__,flush=True)
    sys.modules["original"]=upstream
    sys.modules["window"]=window
    seed=42
    cfg=transformers.Qwen2Config(vocab_size=96,hidden_size=32,num_hidden_layers=28,num_attention_heads=4,
             num_key_value_heads=2,intermediate_size=64,max_position_embeddings=1024,
             tie_word_embeddings=False,bos_token_id=1,eos_token_id=2,pad_token_id=0,use_cache=False)
    cfg._attn_implementation="sdpa"
    def model():
        torch.manual_seed(seed)
        base=transformers.Qwen2ForCausalLM(cfg)
        base.requires_grad_(False)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        return base
    targets=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    base=model()
    lora=peft.LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=0.05,target_modules=targets)
    tmp=peft.get_peft_model(base,lora)
    for k,p in tmp.named_parameters():
        if ".lora_B." in k:
            torch.nn.init.normal_(p,0,.04)
    teacher=path/"fixture"
    tmp.save_pretrained(teacher,save_embedding_layers=False)
    del tmp,base
    class Tokenizer:
        eos_token_id=2
        def decode(self,seq,**kw):
            return "".join(chr(64+t) for t in seq)
        def __call__(self,s,**kwargs):
            return types.SimpleNamespace(input_ids=[ord(v)-64 for v in s])
    tok=Tokenizer()
    samples=[[4,5,6,7,8,9,10,11,12,13,14,2] for _ in range(4)]
    case=[dict(id=str(i),public=[1,7,19+i],teacher=[1,17,18,19+i,28,29],content="GHIJK",
               markers=[dict(kind="数学",quote="HIJ")] if i in (0,3) else []) for i in range(4)]
    opt_info={}
    for arm in ["equal","feedback","local","control"]:
        out=path/arm
        out.mkdir()
        os.chdir(out)
        dump(Path("bind.json"),dict(key=arm,arm="b",opening_multiplier=3 if arm=="control" else 1,
                                    local=arm,backend="local-cuda",simulation="cpu_only"))
        base=model()
        net=peft.PeftModel.from_pretrained(base,teacher,is_trainable=False,local_files_only=True)
        net.load_adapter(str(teacher),adapter_name="snapshot",is_trainable=False)
        net.set_adapter("default")
        for m in net.modules():
            if isinstance(m,torch.nn.Dropout):
                m.p=0
        with torch.no_grad():
            for n,p in net.named_parameters():
                if ".lora_" in n and ".default." in n:
                    p.add_(0.001)
        params=[t for t in net.parameters() if t.requires_grad]
        assert len(params)==392 and base.is_gradient_checkpointing
        original={n:t.detach().clone() for n,t in net.named_parameters()}
        # Exercise the same closure restoration used on the small card.
        source=(HERE.parent/"correction22/desk_boot.py").read_text("utf8")
        code="def tiled"+source.split("def tiled",1)[1].split("for block in",1)[0]
        code+="\ndef fit_tiles"+header.split("def fit_tiles",1)[1].split("assert len(base.model.layers)",1)[0]
        ns=dict(torch=torch,inspect=inspect)
        exec(compile(code,"pinned_tiling.py","exec"),ns)
        for layer in base.model.layers:
            layer.mlp.forward=ns["tiled"](layer.mlp.forward)
            ns["fit_tiles"](layer.mlp)
        opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
        with patch.object(upstream.op,"ids",lambda t,p:p),patch.object(upstream.bridge,"sample",lambda *args:samples):
            learn.step(net,tok,case,"uniform",opt,params,out,1)
        changed=[n for n,t in net.named_parameters() if not torch.equal(t,original[n])]
        assert len(changed)==392 and all(".default." in n and ".lora_" in n for n in changed)
        assert all(t.grad is None for t in net.parameters() if not t.requires_grad)
        traces=rows(out/"rollouts.jsonl")
        assert len(traces)==4 and net.active_adapter=="default"
        assert all(r["kl_range"]==([4,7] if arm=="local" and i in [0,3] else [0,12])
                   for i,r in enumerate(traces))
        assert all(r["offsets"]==[2,5] and len(r["gold"])==6 for r in traces)
        net.save_pretrained(out/"saved",selected_adapters=["default"],save_embedding_layers=False)
        net.eval()
        with torch.no_grad():
            before=upstream.op.logits(net,case[0]["public"],samples[0])
            net.load_adapter(out/"saved",adapter_name="test")
            net.set_adapter("test")
            net.eval()
            assert torch.equal(before,upstream.op.logits(net,case[0]["public"],samples[0]))
        opt_info[arm]=dict(grad=rows(out/"steps.jsonl")[0]["grad"],changed=len(changed),saved=True,
            range=[r["kl_range"] for r in traces],reload=True,teacher_changed=False,
            error=max(r[k] for k in ("kl_error","ce_error") for r in traces))
        print(arm,opt_info[arm],flush=True)
    dump(path/"verified.json",dict(technical=True,synthetic=True,torch=torch.__version__,peft=peft.__version__,
        transformers=transformers.__version__,arms=opt_info,api=0,gpu=False,fit=0,dev=0,
        learn=sha(HERE/"learn.py"),local_train=sha(HERE/"local_train.py"),src=sha(Path(__file__).resolve())))


def start(tag):
    from .desk import gpu,compute_env
    dest=R/tag
    dest.mkdir()
    env=dict(compute_env(),CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    cmd=[str(gpu.LAP),"-B","-u","-X","utf8=0","-m",__spec__.name,"child",tag]
    with (dest/"run.log").open("xb") as f:
        p=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    dump(dest/"process.json",dict(args=cmd,pid=p.pid,at=now(),src=sha(__file__),device="cpu",synthetic=True))
    print(p.pid,dest)


if __name__=="__main__":
    assert re.fullmatch("technical[0-9]+",sys.argv[2])
    {"start":start,"child":child}[sys.argv[1]](sys.argv[2])
