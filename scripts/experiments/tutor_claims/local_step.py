"""Run the exact step and reload path with a narrow random Qwen2 on CPU. Never for scoring."""
import os,sys,importlib.util,shutil
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['OMP_NUM_THREADS']='4'
from .precheck import tokenizer

def run(src,out):
    out.mkdir()
    parent=Path(__file__).resolve().parent
    old=parent.parent/'tutor_repair'
    runner=(old/'runner.py').read_text('utf8')
    engine=runner.replace('device="cuda"','device="cpu"').replace('torch.autocast("cuda", dtype=torch.bfloat16)','torch.autocast("cpu", enabled=False)')
    assert engine!=runner and 'device="cuda"' not in engine
    (out/'engine.py').write_text(engine,'utf8')
    sys.path[:0]=[str(out.resolve()),str(old),str(parent)]
    import engine as e
    import train as t
    assert t.e is e and Path(t.__file__).resolve().parent==parent
    import torch,peft
    from transformers import Qwen2Config,Qwen2ForCausalLM
    tok=tokenizer()
    torch.manual_seed(1216)
    cfg=Qwen2Config(vocab_size=152064,hidden_size=16,intermediate_size=32,num_hidden_layers=28,
      num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=2048,tie_word_embeddings=False,
      attention_dropout=0.,use_cache=False)
    q=Qwen2ForCausalLM(cfg)
    opt=peft.LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
      lora_dropout=0.,task_type='CAUSAL_LM',bias='none')
    net=peft.get_peft_model(q,opt)
    start=out/'parent'
    net.save_pretrained(start,save_embedding_layers=False)
    e.warm.initialize(net,start)
    e.net=net
    e.tok=tok
    e.O=t.O=out
    use=e.rows(src/'smoke.jsonl')[:2]
    p=t.probe(use,'initial')
    e.audit(start,True)
    for name,scale in [('ce',0.),('block',1.)]:
        child=t.step(name,start,use,scale)
        t.probe(use,name+'_held','held',True)
    print('CPU CHECK ONLY',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
