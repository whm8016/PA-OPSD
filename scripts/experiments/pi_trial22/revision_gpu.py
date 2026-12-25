"""One-token correction experiment. No forced wrong drafts, no gradient."""
import json,sys,torch,math,re
from pathlib import Path
from transformers import AutoTokenizer
from scripts.experiments.study_cards.plan_a.train import op,data
base,old,adapter=map(Path,sys.argv[1:4])
pin=sys.argv[4]
assert data.digest(adapter/'adapter_model.safetensors')==pin
assert data.digest(adapter/'adapter_config.json')==sys.argv[5]
assert op.verified_base(old/'pin',base)['base_revision'].startswith('a09a354')
out=Path('result');out.mkdir()
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
model=op.baseline.new_student(base)
model.load_adapter(str(adapter),adapter_name='sft',is_trainable=False)
model.set_adapter('sft')
model.requires_grad_(False).eval()
assert model.active_adapter=='sft' and not any(p.requires_grad for p in model.parameters())
def enc(s):return tok.encode(s,add_special_tokens=False)
assert enc('对')==[32664] and enc('错')==[28726]
def add(p,s):
    return [p[0],dict(role='user',content=p[1]['content']+'\n'+s)]
def measure(todo):
    for i in range(0,len(todo),6):
        batch=todo[i:i+6];ps=[]
        for _,_,p,s in batch:
            pr=op.ids(tok,p)
            assert all(enc(s+a)==enc(s)+enc(a) for a in '对错')
            ps.append(pr+enc(s))
        w=max(map(len,ps));assert w<32768
        x=torch.full((len(ps),w),tok.eos_token_id,device='cuda',dtype=torch.long)
        m=torch.zeros_like(x)
        for j,p in enumerate(ps):
            x[j,-len(p):]=torch.tensor(p,device='cuda')
            m[j,-len(p):]=1
        v=model(input_ids=x,attention_mask=m,position_ids=(m.cumsum(-1)-1).clamp_min(0),logits_to_keep=1,use_cache=False).logits[:,0].float()
        for (r,k,p,s),a,b,ids in zip(batch,v[:,32664].tolist(),v[:,28726].tolist(),ps,strict=True):
            assert math.isfinite(a-b)
            r['values'][k]=dict(pick='对' if a>b else '错',margin=a-b,tie=a==b,tokens=ids)
        print(i+len(ps),len(todo),flush=True)
with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
    inputs=data.read_jsonl(Path('data.jsonl'))
    stage=[];result=[];todo=[]
    for it in inputs:
        r=dict(id=it['id'],values={});result.append(r)
        if not it['tests']:continue
        cs=it['contexts'];p=cs['public']
        line=cs['evidence'][1]['content'].split('学情依据：')[-1]
        q=line.split(']')[0]+']'
        h=json.loads(p[1]['content'].split('学情记录\n')[1].splitlines()[0])['可引用历史']
        e,=[u for u in h if u.startswith(q+'\n')]
        timestamp=e.split('时间: ')[-1].splitlines()[0]
        r['truth']='对' if e.endswith('正确') else '错'
        r['qid']=q
        s=f'你之前做过的{q}这道题，你当时做'
        r['prefix']=s
        for k,v in cs.items():todo.append((r,k,v,s))
        stage.append((r,p,s,timestamp,e))
    measure(todo);todo=[]
    for r,p,s,t,e in stage:
        draft=s+r['values']['public']['pick']+'了。'
        base_note='请复核下面的草稿，保留正确内容并纠正错误，再给学生回复。草稿：'+draft
        for k,extra in [('self',''),('locate','\n核查意见：请对照时间为'+t+'的对应历史记录，检查草稿中的正误。'),
                        ('evidence_retry','\n核查意见：请核对正误。对应记录如下。\n'+e)]:
            todo.append((r,k,add(p,base_note+extra),s))
    measure(todo)
with (out/'results.jsonl').open('x') as f:
    for r in result:print(json.dumps(r,ensure_ascii=False),file=f)
assert data.digest(adapter/'adapter_model.safetensors')==pin
(out/'stats.json').write_text(json.dumps(dict(n=len(inputs),updates=0,pin=pin,peak=torch.cuda.max_memory_allocated())))
