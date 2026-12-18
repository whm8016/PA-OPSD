"""A single frozen base and isolated AdamW states with identical presentations."""
import sys,os,subprocess as sp,hashlib,time
from .start import Engine,room,Path,add,read,rows,write,digest,generate
from .objective import plan,loss
from ..tutor_balance.evolve import save
def snapshot(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def corpus(b):
    d=b/'build01';cfg=read(d/'manifest.json')
    assert cfg['sha']==digest(d/'examples.jsonl') and cfg['plan']==digest(b/'训练对照.md')
    assert cfg['raw']==digest(b/'start01/fit.jsonl')==read(b/'start01/done.json')['sha']['fit.jsonl']
    ts=rows(d/'examples.jsonl')
    assert len(ts)==12 and cfg['count']==sum(len(t['target']) for t in ts)
    for t,x in zip(ts,rows(b/'panel01/fit.jsonl'),strict=True):assert all(t[k]==v for k,v in x.items())
    return ts
def feedback(b,key,name,prior,run=None):
    d=b/(name+'_score')
    assert digest(d/'audit.jsonl')==read(d/'summary.json')['sha']
    a=[x for x in rows(d/'audit.jsonl') if x['name']==key]
    path=b/'start01/fit.jsonl' if key=='parent' else b/run/(key+'.jsonl')
    result={}
    for x,y in zip(a,rows(path),strict=True):
        assert x['text']==y['content'] and x['i']==y['i']
        result[x['i']]=prior[x['i']] if x['code']=='?' else x['code']
    assert len(result)==12
    return result
def optimizer(net):
    import torch
    return torch.optim.AdamW(net.params.values(),lr=2e-5,weight_decay=0.,foreach=False)
def step(net,opt,ts,codes,tag,check=False):
    import torch
    net.train_mode()
    assert len(ts)==4 and net.frozen()
    opt.zero_grad(set_to_none=True)
    pre=net.flat()
    costs=[]
    for t in ts:
        room()
        costs.append(loss(net,t,codes[t['i']],1/len(ts),tag))
    before=sum(costs)/len(costs)
    g=net.flat(True)
    assert torch.isfinite(g).all()
    nonzero=sum(float(p.grad.norm())>0 for p in net.params.values())
    norm=float(torch.nn.utils.clip_grad_norm_(list(net.params.values()),1.0,error_if_nonfinite=True))
    assert norm>0 and nonzero==392
    opt.step();opt.zero_grad(set_to_none=True)
    post=net.flat()
    delta=float((post-pre).double().norm())
    first=opt.state[next(iter(net.params.values()))]
    assert net.frozen() and torch.isfinite(post).all() and delta>0
    record=dict(tag=tag,ids=[x['i'] for x in ts],tokens=sum(len(t['target']) for t in ts),loss=before,
                lr=opt.param_groups[0]['lr'],nonzero=nonzero,grad=norm,step=int(first['step']),change=delta,pre=snapshot(pre),post=snapshot(post),
                frozen=True,peak=torch.cuda.max_memory_allocated())
    if check:
        record['after']=sum(loss(net,t,codes[t['i']],0,tag) for t in ts)/len(ts)
    add(net.o/'steps.jsonl',record)
    print(tag,record['step'],norm,delta,before,record.get('after'),flush=True)
    if check:assert record['after']<before
    return record
def setup(o):
    import torch
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.use_deterministic_algorithms(True)
    o.mkdir()
    b=o.parent
    ts=corpus(b)
    codes=feedback(b,'parent','init01',{})
    net=Engine(o,[])
    for t in ts:
        assert net.tok.apply_chat_template(t['public'],tokenize=True,add_generation_prompt=True)==t['prompt']
        assert net.tok.encode(''.join(t['segments']),add_special_tokens=False)==t['opening']+t['target'][:-1]
    write(o/'bound.json',dict(schedule=digest(b/'训练对照.md'),data=digest(b/'build01/examples.jsonl'),feedback=digest(b/'init01_score/audit.jsonl'),
        files={f.name:digest(f) for f in Path(__file__).parent.glob('*.py') if f.name in ['objective.py','fit.py','start.py']},parent=snapshot(net.start)))
    return ts,codes,net
def smoke(o):
    import torch
    ts,codes,net=setup(o)
    z=loss(net,ts[0],codes[ts[0]['i']],0,'zero')
    assert torch.equal(net.flat(),net.start) and net.frozen()
    write(o/'zero.json',dict(loss=z,unchanged=True,steps=0))
    opt=optimizer(net)
    rec=step(net,opt,ts[:4],codes,'short',True)
    assert abs(rows(o/'tokens.jsonl')[0]['loss']-z)<1e-4
    del opt
    net.put(net.start)
    repeat=step(net,optimizer(net),ts[:4],codes,'repeat',True)
    assert rec['post']==repeat['post'] and rec['grad']==repeat['grad']
    generate(net,ts[4:6],'check',2)
    net.put(net.start)
    assert net.frozen() and torch.equal(net.flat(),net.start)
    write(o/'done.json',dict(step=rec,reset=True,sha={f.name:digest(f) for f in o.glob('*.jsonl')}))
if __name__=='__main__':smoke(Path(sys.argv[1]))
