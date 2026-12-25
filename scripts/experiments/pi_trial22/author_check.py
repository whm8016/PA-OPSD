"""Offline replay of archived LongTutor traces and the authors' loss function. Run from repo root with a fresh output path."""
from pathlib import Path
import ast, json, hashlib, csv, sys, subprocess, statistics as st
import torch
import torch.nn.functional as F
O=Path("outputs/pa_opsd/pi_trial22_20261222_r1")
out=O/sys.argv[1]
out.mkdir()
sha="ae7d2519e94920c4eb6206c0c26de46d9c50abae"
m={"upstream":sha,"torch":str(torch.__version__),"seed":42,"hashes":{},"gpu":0,"api":0}
def read(f):
    b=(O/f).read_bytes()
    m["hashes"][str(f)]=hashlib.sha256(b).hexdigest()
    return b.decode("utf-8-sig")
def lines(f):return [json.loads(s) for s in read(f).splitlines()]
def extract(src,name):
    f,=[n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name==name]
    f.decorator_list=[]
    env={"torch":torch,"F":F}
    exec(compile(ast.Module(body=[f],type_ignores=[]),name,"exec"),env)
    return env[name]
src=subprocess.check_output(["git","show",sha+":opsd_trainer.py"]).decode()
official=extract(src,"generalized_jsd_loss")
local=extract(read("queue01_C_fit/payload/prior.py"),"forward_kl")
torch.manual_seed(42)
s=torch.randn(1,13,101,requires_grad=True)
t=torch.randn_like(s)
labels=torch.ones((1,13),dtype=torch.long)
labels[:,11:]=-100
def run(v):return float(v.detach()),torch.autograd.grad(v,s)[0]
v,g=run(local(s[0,:11],t[0,:11]))
checks={}
for key,temp,clip in [("unclipped",1.,None),("only_clip",1.,.06),("only_temperature",1.1,None),("8b_nonthink_loss",1.1,1e-7)]:
    loss,grad=run(official(s,t,labels=labels,beta=0,temperature=temp,token_clip=clip))
    checks[key]=dict(value=loss,difference=abs(loss-v),max_abs_grad_diff=(grad-g).abs().max().item(),cosine=F.cosine_similarity(g.flatten(),grad.flatten(),dim=0).item())
    assert grad[:,11:].count_nonzero()==0
    if key=="unclipped": assert abs(loss-v)<1e-6 and torch.allclose(g,grad,atol=1e-7)
m.update(synthetic=checks,local_value=v)
fit=lines('probe02/fit.jsonl')
dev=lines('probe02/dev.jsonl')
p=lines('probe02_p128/result/results.jsonl')
rev=lines('queue01_rev128/result/results.jsonl')
ids=[r['id'] for r in fit]
assert len(set(ids))==len(fit)==128 and len(dev)==140
assert [r['id'] for r in rev]==[r['id'] for r in p]==ids
assert not {i.split('||')[0] for i in ids}&{r['id'].split('||')[0] for r in dev}
m['fit_ids']=ids
m['dev_ids']=[r['id'] for r in dev]
scores=list(csv.DictReader(read('nightReport01/首答与评分.csv').splitlines(keepends=True)))
obs={}
for a in 'ABCDE':
    path='queue01_'+a+'_fit' if a in 'ABC' else 'night01_'+a+'_fit_01'
    rows=lines(path+'/result/rollouts.jsonl')
    assert [r['id'] for r in rows]==ids
    assert all(r['gold']==q['targets'] for r,q in zip(rows,p))
    sc=[r for r in scores if r['组别']==a]
    assert [r['样本'] for r in sc]==m['dev_ids']
    record=json.loads(read(path+'/verified.json'))
    assert record['teacher_unchanged'] and record['steps']==32 and record['reloaded']
    h=obs[a]=dict(dev={key:st.mean(float(r[key]) for r in sc) for key in ('历史','策略','连贯','易懂','四维')},opening=sum(r['首答'].startswith('小同学') for r in sc),ce=st.mean(r['ce'] for r in rows),ce_weight=rows[0]['ce_weight'])
    for term in ['ce']+(['kl'] if a!='A' else []):
        gs=[r[term+'_gradient'] for r in rows]
        assert all(len(g)==len(r['gold' if term=='ce' else 'tokens']) for g,r in zip(gs,rows))
        energy=lambda k:sum(x*x for g in gs for x in g[:k])
        h[term+'_first32']=dict(squared_norm_share=energy(32)/energy(None),position_share=sum(len(g[:32]) for g in gs)/sum(map(len,gs)))
    if a!='A':
        h['kl']=st.mean(r['kl'] for r in rows)
        h['kl_weight']=rows[0]['kl_weight']
m['arms']=obs
m['prefix']={}
for name in ['public','evidence','combined']:
    take=[(r['truth'],r['values'][name]['margin']) for r in rev if r['values']]
    assert len(take)==118
    m['prefix'][name]={k:dict(n=len(v),min=min(v),max=max(v),choose_correct=sum(x>0 for x in v)) for k in '对错' for v in [[x for y,x in take if y==k]]}
i=1
card=dev[i]['public'][1]['content']
hist=json.loads(card.split('学情记录\n')[1].splitlines()[0])['可引用历史']
assert len(hist)==4 and all(e.endswith("错误") for e in hist)
m['example']=dict(input=card,scores=[r for r in scores if r['样本']==m['dev_ids'][i]])
m['paired']=json.loads(read('morning02/verified.json'))['pairs']
m['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(out/'results.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
print(checks,m['prefix'])
for k,v in obs.items():print(k,v)
