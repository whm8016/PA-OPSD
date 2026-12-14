"""Full-response paired privileged OPD. Run as a script beside cf_public.py."""
import argparse,json,random,time
from pathlib import Path
import torch
from cf_public import b,ids,devset,public,prompt,init,generate,ROOT,SELECT
from cf_replay import correction
from cf_loss import objective,supervised
op=b.op
data=b.data
PIN='ea7b40e37c091c41a4c0eea5ba19ed0812bb32d0dc9aa46bbcdc96ed0d756280'

def teacher(msg,ref):
    s,u=msg
    return [s,dict(u,content=u['content']+'\n备课示范（数学关系以此为准，接着已有文字自然讲，不提备课）：\n'+ref)]
def records(tok):
    assert data.digest(ROOT/'packet/train.jsonl')==b.TRAIN
    assert data.digest(Path('train.jsonl'))==PIN
    records=b.packet_rows(ROOT/'packet','train')
    rows=[]
    for x in data.read_jsonl(Path('train.jsonl')):
        if x['source']=='real':
            r=records[x['index']]
            assert r['id']==x['id']
            msg=public(r,x['k'])
        else:
            msg=prompt(x['now'],x['old'],x['prediction'],records[0]['public'][0],x['count'])
        v,z=[tok.encode(x[s],add_special_tokens=False) for s in ('ref','foil')]
        j=next(i for i,(a,c) in enumerate(zip(v,z)) if a!=c)
        assert len(x['edits'])==2
        p=ids(tok,msg)
        good,bad=[ids(tok,teacher(msg,x[s])) for s in ['ref','foil']]
        assert good!=bad and max(map(len,[p,good,bad]))+192<=32768
        rows.append(dict(id=x['id'],p=p,g=good,n=bad,ref=v+[tok.eos_token_id],pivot=j,
                         edit=x['edits'],a=v[j],b=z[j],decoded=[tok.decode([v[j]]),tok.decode([z[j]])]))
    assert len(rows)==188
    return rows
def write(f,x):
    with f.open('a',encoding='utf8') as stream:
        print(json.dumps(x,ensure_ascii=False),file=stream)
def score(m,x,s,r,method):
    if method=='sft':return supervised(x,s)
    with torch.no_grad(),m.disable_adapter():
        y=op.logits(m,r['g'],s)
        z=op.logits(m,r['n'],s)
        checks=[]
        for t in (r['g'],r['n']):
            v=op.logits(m,t+r['ref'][:r['pivot']],[r['a']])[0].float()
            checks.append(v[r['a']]-v[r['b']])
        delta=torch.stack(checks)
    loss,parts=objective(x,y,z,r['a'],r['b'],False,delta)
    parts['check']=delta
    return loss,parts
def run(args):
    out=Path(args.name);out.mkdir()
    m,tok,rev=init()
    train=records(tok)
    all_dev=devset()
    assert not {r['id'].split('||')[0] for r in train}&{r['id'].split('||')[0] for r in all_dev}
    size=args.batch
    if args.smoke:train=train[:2*size]
    params=[p for p in m.parameters() if p.requires_grad]
    assert all('.lora_' in k for k,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0)
    data.write_json(out/'config.json',dict(args=vars(args),train=PIN,ids=[r['id'] for r in train],dev=b.DEV,selector=SELECT,base=rev,
        source={s:data.digest(Path(s+'.py')) for s in ['cf_train_v2','cf_public','cf_loss','cf_replay']},params=sum(p.numel() for p in params),
        steps=(len(train)+size-1)//size,limit=192,accum=size,init=42))
    for r in train:write(out/'inputs.jsonl',r)
    start=time.time()
    count=0
    total=0
    for i in range(0,len(train),size):
        batch=train[i:i+size]
        torch.manual_seed(args.seed+i)
        opt.zero_grad(set_to_none=True)
        if args.method=='sft':
            seqs=[r['ref'] for r in batch]
            m.train()
        else:
            seqs=b.sample(m,tok,[r['p'] for r in batch],args.limit,args.method=='fixed')
        used=0
        for j,(r,s) in enumerate(zip(batch,seqs,strict=True)):
            assert s
            if j==0:
                with torch.no_grad(),m.disable_adapter():
                    before=op.logits(m,r['g'],s).cpu()
            x=op.logits(m,r['p'],s)
            x.retain_grad()
            if j==0:student=x.detach().cpu()
            loss,parts=score(m,x,s,r,args.method)
            (.6*loss/len(batch)).backward()
            direct=x.grad.float().norm(dim=-1)
            assert torch.isfinite(direct).all() and direct.max()>0
            if args.smoke and args.method!='sft':
                with torch.no_grad(),m.disable_adapter():
                    y=op.logits(m,r['g'],s)
                    w=parts['weight']
                    expected=(x.float().softmax(-1)-y.float().softmax(-1))*(w/w.sum())[:,None]*.6/len(batch)
                    err=(x.grad.float()-expected).abs().max().item()
                    assert torch.allclose(x.grad.float(),expected,atol=1e-5,rtol=.009),err
                    if j==0:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            full=m(input_ids=torch.tensor([r['g']+s[:-1]],device='cuda'),use_cache=False).logits[0]
                        u=full[len(r['g'])-1:]
                        rel=(u.float()-y.float()).norm()/y.float().norm()
                        tv=(u.float().softmax(-1)-y.float().softmax(-1)).abs().sum(-1)*.5
                        write(out/'alignment.jsonl',dict(relative=rel.item(),tv_max=tv.max().item(),wrong_offset=(u[1:].float()-y[:-1].float()).norm().item()/y[:-1].float().norm().item()))
                        assert rel<.01 and tv.max()<.05
                        del u,tv
                        del full
                    del expected,y
            else:err=None
            anchor=op.logits(m,r['p'],r['ref'])
            anchor.retain_grad()
            j0=r['pivot']
            replay,stat=correction(anchor,r['ref'],j0,parts['check'],parts['exact'],args.method=='repair')
            (.4*replay/len(batch)).backward()
            ag=anchor.grad.float().norm(dim=-1)
            assert torch.isfinite(ag).all() and ag[j0]>0
            adv={k:t.tolist() for k,t in stat.items()}
            if args.smoke:
                with torch.no_grad():
                    unit=anchor[j0].float().softmax(-1)
                    unit[r['a']]-=1
                    refgrad=unit*.4*stat['w'][j0]/stat['w'].sum()/len(batch)
                    assert torch.allclose(anchor.grad[j0].float(),refgrad,atol=1e-5,rtol=.009)
                    adv['max_error']=(anchor.grad[j0].float()-refgrad).abs().max().item()
            write(out/'replay.jsonl',dict(id=r['id'],j=j0,anchor_grad=ag.tolist(),objective=.4*replay.item()+.6*loss.item(),**adv))
            del anchor,stat,ag,replay
            v={k:t.tolist() for k,t in parts.items()}
            used+=sum(v.get('valid',[]))
            total+=len(s)
            write(out/'rollouts.jsonl',dict(id=r['id'],tokens=s,response=tok.decode(s),loss=loss.item(),direct=direct.tolist(),err=err,**v))
            del x,parts,loss
        grad=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
        opt.step()
        count+=used
        r,s=batch[0],seqs[0]
        with torch.no_grad():
            with m.disable_adapter():assert torch.equal(before,op.logits(m,r['g'],s).cpu())
            delta=(op.logits(m,r['p'],s).cpu().float()-student.float()).norm().item()
        assert grad>0 and delta>0
        write(out/'steps.jsonl',dict(step=i//size+1,n=len(batch),grad=grad,lr=opt.param_groups[0]['lr'],delta=delta,equal=True,gate=used,nt=sum(map(len,seqs))))
        print(i+len(batch),round(time.time()-start,1),grad,delta,count,total,flush=True)
    norms=op.baseline.update_norms(m)
    assert any(x['frobenius']>0 for x in norms.values())
    m.eval();m.save_pretrained(out/'adapter')
    with torch.no_grad():
        a=op.logits(m,r['p'],s)
        m.load_adapter(out/'adapter',adapter_name='check')
        m.set_adapter('check');m.eval()
        assert torch.equal(a,op.logits(m,r['p'],s))
    data.write_json(out/'receipt.json',dict(steps=i//size+1,norms=norms,reload=True,sha=data.digest(out/'adapter/adapter_model.safetensors'),
         valid=count,tokens=total,peak=torch.cuda.max_memory_allocated()))
    (out/'generate').mkdir()
    if args.smoke:all_dev=[r for sel in [True,False] for r in [x for x in all_dev if bool(x['selected'])==sel][:2]]
    generate(m,tok,all_dev,out/'generate/responses.jsonl')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('method',choices=['repair','mixed'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=int,default=96)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
