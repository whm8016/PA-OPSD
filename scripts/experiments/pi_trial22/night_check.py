"""CPU regression for the actual masks, prefix hooks and active cue routes using small synthetic logits."""
import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from .run import O, dump, rows, sha, save, SRC
from ..expert21 import engine, encode, prompt
from . import night_learn as learn

class Tokenizer:
    eos_token_id=151645
    def decode(self, seq, skip_special_tokens=True, **kwargs):
        return engine().decode(seq,skip_special_tokens=skip_special_tokens)
    def encode(self, s, **kwargs):
        return encode(s)
    def apply_chat_template(self,messages,**kwargs):
        return ''.join(f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n" for x in messages)+"<|im_start|>assistant\n"

class Example(torch.nn.Module):
    generation_config=SimpleNamespace(eos_token_id=151645)
    active_adapter="default"
    def __init__(self):
        super().__init__()
        self.values=torch.nn.Parameter(torch.zeros(1,151646))
    def forward(self,input_ids,logits_to_keep):
        return self.values.expand(logits_to_keep,-1)+float(input_ids.shape[-1])*1e-6 if self.active_adapter=="default" else torch.arange(151646)[None,:].expand(logits_to_keep,-1)*1e-5
    def generate(self,x,**kwargs):
        return torch.cat((x,torch.tensor([encode("先想一想。")+[151645]])),dim=1)

def logits(model,p,s):
    return model(input_ids=torch.tensor([p+s[:-1]]),logits_to_keep=len(s))

@torch.no_grad()
def frozen(model,p,s):
    model.active_adapter="snapshot"
    model.requires_grad_(False)
    try:
        return logits(model,p,s)
    finally:
        model.active_adapter="default"
        model.requires_grad_(True)

def main(root):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    torch.set_num_threads(2)
    src=O/'night01/G_short/payload'
    sys.path.insert(0,str(src.resolve()))
    samples=rows(O/'queue01_C_short/result/rollouts.jsonl')
    batch=rows(src/'fit.jsonl')
    for x in batch:
        x['full']=encode(x['content'])+[151645]
    def append(p,v):
        with p.open('a',encoding='utf8') as f:
            import json
            print(json.dumps(v,ensure_ascii=False),file=f)
    trainer=SimpleNamespace(append=append,op=SimpleNamespace(logits=logits,ids=lambda t,m:prompt(m)),frozen=frozen,
        bridge=SimpleNamespace(sample=lambda *a:[x['tokens'] for x in samples]))
    state={}
    assert sha(src/'learn.py')==sha(SRC/'night_learn.py')
    assert sha(src/'corrections.py')==sha(SRC/'corrections.py')
    dump(root/'config.json',dict(entry=sha(SRC/'night_check.py'),device='cpu synthetic',api=0,ids=[x['id'] for x in batch]))
    with patch.dict(sys.modules,{'scripts.experiments.study_cards.plan_a':SimpleNamespace(train=trainer)}):
        for arm in 'DEFGH':
            net=Example()
            params=list(net.parameters())
            opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.)
            out=root/arm
            out.mkdir()
            learn._step(net,Tokenizer(),batch,arm,opt,params,out,1)
            probs=rows(out/'rollouts.jsonl')
            z=probs[2]
            info=z['intervention']
            if arm in 'FGH':
                assert info['accepted'] and info['cut']==3
                gradients=z['ce_gradient' if arm=='F' else 'kl_gradient']
                assert not any(gradients[:3]) and max(gradients[3:])>0
            state[arm]=dict(step=rows(out/'steps.jsonl')[0],ce=max(x['ce_error'] for x in probs),
                            kl=max(x.get('kl_error_rel',0.) for x in probs))
            print(arm,state[arm]['step']['grad'],flush=True)
    dump(root/'verified.json',state)

if __name__=='__main__':
    main(O/sys.argv[1])
