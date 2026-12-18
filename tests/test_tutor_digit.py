from types import SimpleNamespace
import torch
from scripts.experiments.tutor_drift.digit import Guard,advance
class Tok:
    def get_vocab(self):return {str(k):k for k in range(10)}|{'[':10,' [':11,']':12,'.':13}
    def encode(self,s,add_special_tokens):return [int(s)]
    def convert_tokens_to_ids(self,s):return int(s)
def test_opening_only():
    tok=Tok()
    cfg=SimpleNamespace(repetition_penalty=1.05)
    m=SimpleNamespace(get_output_embeddings=lambda:SimpleNamespace(out_features=14),generation_config=cfg)
    ads={'vocab':torch.tensor([7,8]),'A':torch.ones(1,1),'B':torch.tensor([[8.,3.]])}
    g=Guard(tok,m,ads,'7')
    g.before(None,(),{'input_ids':torch.tensor([[10,2],[3,4]])})
    assert not g.state.any()
    for ids,expected in [([11,3],[True,False]),([7,10],[True,True]),([12,2],[False,True]),([8,12],[False,False])]:
        g.before(None,(),{'input_ids':torch.tensor(ids)[:,None]})
        assert g.state.tolist()==expected
        raw=torch.zeros(2,1,14,dtype=torch.bfloat16);raw[:,:,7]=1.
        out=g.after(None,(torch.ones(2,1,1),),raw)
        assert out[:,0,7].tolist()==[1 if s else 9 for s in expected]
        assert out[:,0,8].tolist()==[3,3]
        assert torch.all(out[:,:,:7]==0)
        assert raw[:,0,7].tolist()==[1,1]
def test_peft_generation_hooks():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from peft import LoraConfig,get_peft_model
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=14,hidden_size=16,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,intermediate_size=24,bos_token_id=1,eos_token_id=13,pad_token_id=13))
    m=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=2,target_modules=['q_proj'])).eval().requires_grad_(False)
    m.generation_config.repetition_penalty=1.05
    g=Guard(Tok(),m,{'vocab':torch.tensor([7,8]),'A':torch.ones(16,1),'B':torch.ones(1,2)},'7')
    a=m.get_base_model().register_forward_pre_hook(g.before,with_kwargs=True)
    b=m.get_output_embeddings().register_forward_hook(g.after)
    ids=torch.tensor([[4,10],[3,2],[8,7],[4,5]])
    with torch.inference_mode():
        z=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=6,do_sample=False,use_cache=True)
    a.remove();b.remove()
    ys=[]
    for row in z[:,2:].tolist():
        ys.append(dict(tokens=row[:row.index(13)+1] if 13 in row else row))
    assert len(g.export(ys))==4
