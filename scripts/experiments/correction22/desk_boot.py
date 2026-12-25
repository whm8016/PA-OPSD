"""Offline RTX replay only. Copies the pinned projector and checks every student and snapshot tensor."""
import sys, hashlib, json, time, os, ctypes, zipfile, subprocess
from pathlib import Path

assert __debug__ and not ctypes.windll.kernel32.GetConsoleWindow()
assert os.getenv("HF_HUB_OFFLINE")=="1" and os.getenv("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
p=Path("payload")
out=Path("result")
out.mkdir()
root=Path(sys.argv[1]).resolve()
cfg=json.loads((p/"bind.json").read_text("utf8"))
assert cfg["backend"]=="local-cuda" and Path.cwd().resolve().parent==root/"outputs/pa_opsd/correction22_20261220_r1"

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def space():
    state=(ctypes.c_ulonglong*8)()
    state[0]=ctypes.sizeof(state)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))
    return int(state[2]),int(state[4])

def read(k):
    return [json.loads(l) for l in (p/(k+".jsonl")).read_text("utf8").splitlines()]

def info():
    return subprocess.run(["nvidia-smi","--query-gpu=uuid,name,memory.total,memory.free","--format=csv,noheader,nounits"],
        check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW,timeout=15).stdout.decode().strip().split(", ")

card=info()
assert len(card)==4 and card[0]==cfg["uuid"] and card[1]==cfg["card"]
free,commit=space()
assert free>=7*2**30 and commit>=17*2**30,(free,commit)
assert int(card[3])>=cfg["minfree"],card
for name,h in cfg["sha"].items():
    assert Path(name).name==name and sha(p/name)==h
tree=Path("runtime")
tree.mkdir()
with zipfile.ZipFile(p/"code.zip") as archive:
    assert all(".." not in n and n.endswith(".py") and not n.startswith("/") and "\\" not in n for n in archive.namelist())
    archive.extractall(tree)
sys.path.insert(0,str(tree.resolve()))
import torch, transformers, peft, bitsandbytes
from importlib.metadata import version
from scripts.experiments.study_cards.plan_a import train as tr,warm
assert Path(tr.__file__).resolve().is_relative_to(tree.resolve())
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.device_count()==1
versions={k:version(k) for k in cfg["versions"]}
assert versions==cfg["versions"] and torch.cuda.get_device_name()==card[1]
basepath=root/"data/models/qwen2.5-7b-instruct-a09a354"
parent=root/"outputs/pa_opsd/matched420_bupt_20261215_r1/sft420/adapter"
assert warm.validate(parent)==cfg["parent"]
assert set(z.name for z in basepath.iterdir() if z.is_file())==set(cfg["base_files"])
assert all(sha(basepath/n)==value for n,value in cfg["base_files"].items())
meta=dict(versions=versions,device=card,cuda=torch.version.cuda,src=sha(p/"bind.json"),base=cfg["revision"],
          snapshot=cfg["parent"],forward_only=True,console=False,threads=torch.get_num_threads(),steps=0,api=0)
(out/"platform.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
print("verified",cfg["arm"],cfg["smoke"],versions,card,flush=True)
dtype=torch.bfloat16
torch.manual_seed(42)
transformers.set_seed(42)
tok=transformers.AutoTokenizer.from_pretrained(basepath,local_files_only=True)
# Same NF4 quantization, dtype and 80-position MLP tiles as tutor_twins/local.py.
base=transformers.AutoModelForCausalLM.from_pretrained(basepath,local_files_only=True,dtype=dtype,
    attn_implementation="sdpa",device_map={"":0},
    quantization_config=transformers.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
emb=[base.get_input_embeddings().weight,base.get_output_embeddings().weight]
for t in base.parameters():
    t.requires_grad_(False)
    if any(t is e for e in emb):assert t.dtype==dtype
    elif t.dtype in [torch.bfloat16,torch.float16]:t.data=t.data.float()
base.config.use_cache=False
net=peft.PeftModel.from_pretrained(base,parent,is_trainable=False,local_files_only=True)
net.load_adapter(str(parent),adapter_name="snapshot",is_trainable=False)
net.set_adapter("default")
net.eval()

def tiled(fn):
    def fun(x):
        if x.size(1)<=80:return fn(x)
        return torch.cat([fn(u) for u in x.split(80,dim=1)],dim=1)
    return fun

for block in net.get_base_model().model.layers:
    block.mlp.forward=tiled(block.mlp.forward)
assert not any(t.device.type!="cuda" for t in net.parameters())
for m in net.modules():
    if isinstance(m,torch.nn.Dropout):m.p=0
layers=[m for m in net.modules() if isinstance(m,bitsandbytes.nn.Linear4bit)]
assert len(layers)==196 and all(m.weight.quant_state.quant_type=="nf4" and m.weight.quant_state.nested for m in layers)
params=[t for t in net.parameters() if t.requires_grad]
assert len(params)==392 and all(t.dtype==torch.float32 and t.is_cuda for t in params)
assert net.generation_config.repetition_penalty==1.05
warm.audit(net,parent,initial=True)
torch.cuda.empty_cache()
print("loaded",torch.cuda.mem_get_info(),space(),flush=True)
start=time.time()
