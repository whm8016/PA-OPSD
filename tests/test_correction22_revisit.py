"""Adapter identity and masking on a tiny local Qwen2. No GPU or downloaded model required."""
import json,sys,time,runpy,pytest
from types import SimpleNamespace
import torch
from scripts.experiments.correction22 import SRC,sha,read,rows
from scripts.experiments.correction22.revisit import effects

def test_averaging():
    a=dict(sources=["ce"],i=0,margins={"ce":1,"base":0,"kl":1,"mix":-1})
    b=dict(sources=["mix","ce"],i=0,margins={"ce":2,"base":1,"kl":-1,"mix":-1})
    c=dict(sources=["mix"],i=1,margins={"ce":-1,"base":0,"kl":1,"mix":1})
    z=effects([a,b,c],["1","1","2"],"union")
    assert z["ce"]["people"]==2 and z["ce"]["positions"]==3 and z["ce"]["conditional"]["mean"]==0
    assert z["ce"]["all"]["n"]==3 and z["kl"]["lost"]==1 and z["kl"]["fixed"]==2
    assert effects([a,b,c],["1","1","2"],"local")["ce"]["positions"]==0

@pytest.mark.parametrize("fallback",[False,True])
def test_same_position(monkeypatch,tmp_path,fallback):
    from peft import get_peft_model,LoraConfig
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from scripts.experiments.study_cards.plan_a import train as tr, warm
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config=Qwen2Config(vocab_size=152064,hidden_size=16,num_hidden_layers=28,num_attention_heads=2,
                       num_key_value_heads=2,intermediate_size=16,tie_word_embeddings=True)
    base=Qwen2ForCausalLM(config)
    lora=LoraConfig(r=2,lora_alpha=4,task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model=get_peft_model(base,lora)
    parent=tmp_path/"parent"
    model.save_pretrained(parent,save_embedding_layers=False)
    params=[p for p in model.parameters() if p.requires_grad]
    assert len(params)==392
    jobs={}
    for arm in ("ce","mix","kl"):
        with torch.no_grad():
            for p in params:p.add_(torch.rand_like(p)*.03)
        tag=arm+"_smoke99"
        d=tmp_path/tag/"result/adapter"
        model.save_pretrained(d,save_embedding_layers=False)
        jobs[arm]=dict(folder=tag,files={n:sha(d/n) for n in ("adapter_model.safetensors","adapter_config.json")})
    # Substitute only the synthetic fixture's parent hashes. Real weights are validated by the production bundle.
    monkeypatch.setattr(warm,"PARENT",sha(parent/"adapter_model.safetensors"))
    monkeypatch.setattr(warm,"CFG",sha(parent/"adapter_config.json"))
    warm.initialize(model,parent)
    warm.audit(model,parent,initial=True)
    here=tmp_path/"revisit_smoke99"
    out=here/"result"
    out.mkdir(parents=True)
    monkeypatch.chdir(here)
    xs=[dict(id=str(i),i=i,public=[2,1],anchor=[2,5],cuts=[dict(num=0,a=5,b=2,pre=[1,6,2])]) for i in range(4)]
    tok=SimpleNamespace(eos_token_id=10)
    monkeypatch.setattr(tr.op,"ids",lambda tok,msg:msg)
    fake=SimpleNamespace(net=model,tok=tok,cfg=dict(smoke=True,models=jobs),tr=tr,warm=warm,
        out=out,params=params,parent=parent,read=lambda p:xs,start=time.time())
    monkeypatch.setitem(sys.modules,"boot",fake)
    if fallback:
        class Tiny:
            eos_token_id=10
            def __call__(self,text,add_special_tokens=False):
                assert not add_special_tokens
                return SimpleNamespace(input_ids=[1,6,2,5,3])
        fake.tok=Tiny()
        for i,x in enumerate(xs):
            x.update(teacher=[6,1,2,1],text="example",seq=[1,6,2,5,3,10],k=3 if i else None)
        monkeypatch.syspath_prepend(str(SRC.resolve()))
        monkeypatch.delitem(sys.modules,"revisit_gpu",raising=False)
        runpy.run_path(str(SRC.resolve()/"fallback_gpu.py"),run_name="__main__")
        done=read(out/"done.json")
        assert done["records"]==30 and done["steps"]==done["gradients"]==0
        from safetensors import safe_open
        with safe_open(out/"positions.safetensors",framework="pt",device="cpu") as f:
            for a in ("base","mix","ce","kl","teacher"):
                v=rows(out/(a+".jsonl"))
                assert len(v)==4 and v[0]["spot"] is None
                assert all(x["prompt"]==([6,1,2,1] if a=="teacher" else [2,1]) for x in v)
                assert v[1]["spot"]["index"]==(6 if a=="teacher" else 4)
                short,full=[f.get_tensor(a+"_1"+s) for s in ("","_full")]
                assert torch.allclose(short,full,atol=1e-5)
                assert abs(float(full.double().log_softmax(-1)[5])-v[1]["scores"][3])<1e-4
        return
    runpy.run_path(str(SRC.resolve()/"revisit_gpu.py"),run_name="__main__")
    done=read(out/"done.json")
    assert done["records"]==16 and done["steps"]==0 and done["gradients"]==0
    outputs=[rows(out/(k+".jsonl"))[0]["positions"][0] for k in ["base","mix","ce","kl"]]
    assert {x["index"] for x in outputs}=={4}
    assert len(set(x["margin"] for x in outputs))==4
