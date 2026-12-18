"""Real 7B update with snapshot-bound, reviewed negative spans."""
import core as c
from core import e,torch,read,write,rows,digest,math,sys,Path,copy
from loss import priorities
import time,re
def apply(ts,raw,review,tok):
    bank=copy.deepcopy(ts)
    pairs={t['i']:(t,v) for t,v in zip(bank,raw,strict=True)}
    assert set(map(int,review['notes']))==set(pairs) and all(review['notes'].values())
    seen=set()
    for patch in review['edits']:
        i,j,k=patch['i'],patch['slot'],patch['start']
        assert i not in seen and j in (1,2)
        seen.add(i)
        t,v=pairs[i];y=v['tokens'];z=t['traces'][j]
        assert t['id']==v['id'] and t['prompt']==v['prompt'] and tok.decode(y,skip_special_tokens=True)==v['content']
        end=k+len(z['step'])
        assert 0<k<end<=len(y) and tok.decode(y[k:end])==patch['target']
        assert tok.decode(y[:end])==tok.decode(y[:k])+patch['target']
        assert v['content'].startswith(tok.decode(y[:end]))
        assert re.match(r'^小同学，之前的\[\d+\]你做[对错]了。',tok.decode(y[:k]))
        pos=t['traces'][0]
        assert (pos['prefix']+pos['step'])[:k+1]!=y[:k+1]
        assert all(u['prefix']+u['step']!=y[:end] for u in t['traces'])
        t['traces'][j]=dict(prefix=y[:k],step=y[k:end],target=patch['target'],review=review['round'],source=review['sha'])
    return bank

def request(ts,out):
    path=e.O/'third.json'
    sha=digest(e.O/'refresh_round3.jsonl')
    write(e.O/'request.json',dict(round=3,sha=sha))
    print('WAIT_REVIEW',sha,flush=True)
    for _ in range(480):
        if path.is_file():
            req=read(path)
            assert req['sha']==sha and req['round']==3
            return apply(ts,out,req,e.tok)
        time.sleep(2)
    raise RuntimeError('No third-round review received')

def train(m,ts,weights,short):
    pars=[u for u in e.net.parameters() if u.requires_grad]
    assert len(pars)==392 and all(x.p==0 for x in e.net.modules() if isinstance(x,torch.nn.Dropout))
    start=torch.cat([u.detach().flatten() for u in pars])
    opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.,foreach=False)
    def update(data,r,tag):
        torch.use_deterministic_algorithms(True)
        for j in range(0,4 if short else 8,4):
            e.net.train();assert e.net.is_gradient_checkpointing
            opt.zero_grad(set_to_none=True)
            step=2*r-1+j//4
            group=data[j:j+4];ids=[t['i'] for t in group]
            for t in group:
                c.save('actual',dict(tag=tag,step=step,i=t['i'],traces=[{k:u[k] for k in ('prefix','step','target')} for u in t['traces']]))
            logs=[c.update(t,tag,step,weights[t['i']]/4,(step==1 and a==0) or any(u.get('review')==r for u in t['traces'])) for a,t in enumerate(group)]
            assert all(x.grad is None for x in e.net.parameters() if not x.requires_grad)
            assert all(x.grad is not None for x in pars)
            norm=float(torch.nn.utils.clip_grad_norm_(pars,1.))
            assert math.isfinite(norm) and norm>0
            opt.step()
            assert all(int(opt.state[u]['step'])==step for u in pars)
            delta=float((torch.cat([u.detach().flatten() for u in pars])-start).norm())
            assert delta>0
            post=c.check_after(group[0],tag) if step==1 else None
            c.save('steps',dict(tag=tag,step=step,round=r,people=ids,grad=norm,lr=opt.param_groups[0]['lr'],delta=delta,
                after=post,loss=sum(x['loss']*x['scale'] for x in logs)))
            print(tag,step,norm,delta,flush=True)
        changes=e.audit(e.START)
        torch.use_deterministic_algorithms(False)
        assert len(changes)==196 and min(changes)>0
        return dict(steps=step,delta=delta,sha=c.fingerprint(pars,opt))
    first=update(ts,1,'refresh')
    write(e.O/'first.json',first)
    if short:return {'refresh':first}
    assert first['sha']==m['fork']['sha'] and first['steps']==2
    r2=e.infer(ts,'refresh_round2',80,8)
    assert r2==rows(e.D/'static_round2.jsonl')
    rev=read(e.D/'review2.json')
    assert rev['sha']==digest(e.O/'refresh_round2.jsonl') and rev['round']==2
    second=apply(ts,r2,rev,e.tok)
    shared=update(second,2,'refresh')
    write(e.O/'fork.json',shared)
    state=([u.detach().cpu().clone() for u in pars],copy.deepcopy(opt.state_dict()),torch.get_rng_state(),torch.cuda.get_rng_state())
    r3=e.infer(ts,'refresh_round3',80,8)
    third=request(second,r3)
    refreshed=update(third,3,'refresh')
    save('refresh',refreshed)
    with torch.no_grad():
        for u,x in zip(pars,state[0],strict=True):u.copy_(x)
    opt.load_state_dict(state[1])
    torch.set_rng_state(state[2]);torch.cuda.set_rng_state(state[3])
    assert c.fingerprint(pars,opt)==shared['sha']
    write(e.O/'restored.json',shared)
    assert r3==e.infer(ts,'once_round3',80,8)
    once=update(second,3,'once')
    if third==second:assert once==refreshed
    return {'once':once}
def save(tag,r):
    folder=e.O/tag
    e.net.save_pretrained(folder,selected_adapters=['default'])
    write(e.O/(tag+'_receipt.json'),dict(tag=tag,delta=r['delta'],steps=r['steps'],sha=digest(folder/e.W),fingerprint=r['sha'],frozen=True))
def run():
    m=read(e.D/'manifest.json')
    assert __debug__ and m['stage']==sys.argv[1] and m['parent']==e.WEIGHT and m['lr']==1e-5 and m['seed']==1216
    for k,h in m['files'].items():assert digest(e.D/k)==h
    for k,h in m['code'].items():assert digest(k)==h
    assert digest('plan.md')==m['plan']
    e.load();e.restore(e.START)
    ts,dev,replay,extra=[rows(e.D/(k+'.jsonl')) for k in ('train','dev','replay','extra')]
    assert (len(ts),len(dev),len(replay),len(extra))==(8,24,12,15)
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in ts+dev+replay+extra)
    short=m['kind']=='short'
    if short:
        out=e.infer(replay,'restore',192,12)
        assert [v['tokens'] for v in out]==[t['expected'] for t in replay]
        dev=dev[:12]
    state=c.observe(ts,'base_round1')
    assert rows(e.O/'base_round1.jsonl')==rows(e.D/'base_round1.jsonl')
    assert all(u.grad is None for u in e.net.parameters())
    e.audit(e.START,True)
    weights=priorities(state,{})
    write(e.O/'weights.json',weights)
    for tag,r in train(m,ts,weights,short).items():save(tag,r)
    e.net.zero_grad(set_to_none=True)
    for tag in m['arms']+([] if short else ['base','static','pool','live','ce']):
        if tag in m['arms']:folder=e.O/tag;h=read(e.O/(tag+'_receipt.json'))['sha']
        elif tag=='base':folder=e.START;h=m['parent']
        else:folder=Path('../../tutor_claim_20261217_r1/fit02/result')/tag;h=m['refs'][tag]
        assert digest(folder/e.W)==h
        e.restore(folder)
        if tag in m['arms']:e.infer(ts,tag+'_train',192,8)
        e.infer(dev,tag+'_dev',192,12)
        if not short:e.infer(extra,tag+'_extra',192,12)
        e.audit(folder,True)
    write(e.O/'done.json',dict(arms=m['arms'],seed=m['seed'],entry=digest(__file__),generation=dict(train=8,dev=12,extra=12,scan=80,reply=192),
          hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
