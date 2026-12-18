"""Verify prefill, live and frozen choices, disjointness, uniform gradients and readout."""
from .pack import *
from ..tutor_admit.assess import blind
from ..tutor_claim.audit import verify_output
import math
def check_choice(t,z):
    parts=t['seq'];scores={}
    for order,arr in zip(['HMQ','MHQ'],z['losses'],strict=True):
        assert len(arr)==1+sum(map(len,parts.values())) and all(v>=0 and math.isfinite(v) for v in arr)
        for j,k in enumerate(order[:2]):
            left=0 if j==0 else len(parts[order[0]])
            lo,hi=t['spans'][k]
            scores[k+order[0]]=sum(arr[left+lo:left+hi])/(hi-lo)
    assert scores==z['scores'] and z['i']==t['i']
    h=scores['HM']-scores['HH'];m=scores['MH']-scores['MM']
    assert h==z['harm_h'] and m==z['harm_m'] and z['choice']==('M' if m>h else 'H')
    return z['choice']
def check_step(z,idx,picks):
    assert z['lr']==1e-5 and z['err']<2e-6 and z['norm']>0 and math.isfinite(z['loss'])
    if z['j']==0:assert z['shift']<2.5 and math.isfinite(z['after'])
    assert len(z['ids'])==2
    ntok=0
    for i,y,w,g,v in zip(z['ids'],z['labels'],z['weights'],z['gn'],z['part'],strict=True):
        k=picks[str(i)];t=idx[i];parts=t['seq'];keys='HMQ' if k=='H' else 'MHQ'
        labels=sum([parts[u] for u in keys],[])+[151645]
        n=len(labels);ntok+=n
        assert len(y)==len(w)==len(g) and y==[-100]*(len(y)-n)+labels
        assert all(x==0 for x in w[:-n]+g[:-n]) and all(abs(x-.5/n)<1e-8 for x in w[-n:])
        a,c=map(lambda u:len(parts[u]),keys[:2])
        tail=g[-n:];values=[math.hypot(*part) for part in [tail[:a],tail[a:a+c],tail[a+c:]]]
        assert all(u>0 and abs(u-r)<1e-6 for u,r in zip(values,v,strict=True))
    assert ntok==z['tokens']
def diagnose(o,ts):
    truth={x['id']:x for x in rows(PRE.parent/'strict_history_pair_train420_20261210_r2/citation_targets.jsonl')}
    labels=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
    mat=[[0]*5 for _ in labels]
    for t in ts:
        x=truth[t['id']];v=t['prediction']
        assert str(x['current_qid'])==facts(t)[0] and split(t)[2].startswith(v)
        mat[labels.index(x['gold'])][labels.index(v) if v in labels else 4]+=1
        add(o/'matched.jsonl',dict(i=t['i'],q=facts(t)[0],gold=x['gold'],fixed=v))
    cnt=[sum(z) for z in mat];tp=[z[i] for i,z in enumerate(mat)]
    data=dict(classes=labels,matrix=mat,correct=sum(tp),n=cnt,recall=[k/n if n else None for k,n in zip(tp,cnt)],
       macro=sum(2*k/max(1,n+sum(col)) for k,n,col in zip(tp,cnt,zip(*mat)))/4,api=0)
    write(o/'diagnosis.json',data)
def audit(o,stage):
    b=o.parent;base=b/stage;src=b/(stage+'_in');d=base/'result'
    assert read(base/'returned.json')==dict(rc='0',sha=digest(base/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert m['parent']==c['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    ref=read(PRIOR/'fit01/result/config.json')
    assert c['base']==ref['base'] and c['code']==ref['code'] and c['lr']==m['lr']
    assert c['seed']==m['seed']==1216 and c['input']==digest(src/'manifest.json') and c['stage']==m['stage']==stage
    assert done['entry']==m['code']['worker.py']==digest(base/'worker.py')
    assert digest(b/'训练设定.md')==c['plan']==m['plan'] and done['penalty']==1.05 and m['veto']==digest(b/'veto.json') and digest(b/'预注册.md')==m['pre']
    for folder,manifest in [(src,m['files']),(d,done['hashes'])]:
        for f,h in manifest.items():assert digest(folder/f)==h
    train,hold,reasons=dataset(b);tok=Tokenizer.from_file(str(TOK))
    assert train==rows(src/'train.jsonl') and hold==rows(src/'hold.jsonl')
    idx={t['i']:t for t in train}
    mode=m['mode'];seen={};steps=[];receipts={};outputs={};routes={}
    policies=rows(d/'policies.jsonl')
    for z in policies:seen.setdefault(z['tag'],{})[str(z['i'])]=check_choice(idx[z['i']],z)
    assert len(policies)==len(seen)*len(train) and all(len(u)==len(train) for u in seen.values())
    if mode=='read':
        assert not (d/'steps.jsonl').exists() and list(seen)==['parent'] and m['lr']==0
        assert digest(src/'replay.jsonl')==digest(PRIOR/'fit01_in/replay.jsonl')
        for t,x in zip(rows(src/'replay.jsonl'),rows(d/'replay.jsonl'),strict=True):
            verify_output(t,x,tok,192);assert t['expected']==x['tokens']
        initial=seen['parent'];outputs['parent']=rows(d/'parent.jsonl')
    else:
        steps=rows(d/'steps.jsonl');initial=m['prior']
        assert initial==read(b/'audit_fit01/passed.json')['initial']
        short=mode=='short'
        if short:hold=hold[:16]
        rounds=1 if short else 3
        arms=list(m['arms']) if short else ARMS
        assert arms==(['fixed','live'] if short else ARMS)
        assert list(m['arms'])==arms and len(seen)==rounds*len(arms)
        assert len(steps)==rounds*len(arms)*(1 if short else len(train)//2)
        records={v['tag']:v for v in rows(d/'routes.jsonl')}
        for name in arms:
            for r in range(1,1+rounds):
                tag=name+str(r);route=records[tag]['route'];routes[tag]=route
                assert records[tag]['measured']==seen[tag]
                if r==1:assert seen[tag]==initial
                expect={'history':dict.fromkeys(initial,'H'),'math':dict.fromkeys(initial,'M'),'live':seen[tag],'fixed':initial}[name]
                assert route==expect
                rec=receipts[tag]=read(d/(tag+'_receipt.json'))
                assert rec['count']==(1 if short else r*len(train)//2) and rec['delta']>0 and rec['effective']>0 and rec['frozen']
                zz=[z for z in steps if z['tag']==tag]
                assert sum([z['ids'] for z in zz],[])==m['order'][r-1][:(2 if short else len(train))]
                for j,z in enumerate(zz):
                    assert j==z['j'];check_step(z,idx,route)
                outputs[tag]=rows(d/(tag+'.jsonl'))
        if 'fixed1' in receipts:
            assert receipts['fixed1']['sha']==receipts['live1']['sha']
            assert outputs['fixed1']==outputs['live1']
    for ys in outputs.values():
        for t,y in zip(hold,ys,strict=True):verify_output(t,y,tok,192)
    o.mkdir();diagnose(o,hold)
    report=dict(passed=True,initial=initial,steps=len(steps),tokens=sum(v['tokens'] for v in steps),routes=routes,
        receipts=receipts,n=len(hold),tags=list(outputs),empty=sum(not y['content'].strip() for ys in outputs.values() for y in ys),inputs=digest(src/'manifest.json'))
    write(o/'passed.json',report)
    print('n steps tokens',report['n'],report['steps'],report['tokens'],'orders',Counter(initial.values()),'empty',report['empty'])
    for k,r in routes.items():print(k,Counter(r.values()),sum(v!=initial[u] for u,v in r.items()))
def mix(o,stage):
    b=o.parent;o.mkdir()
    _,hold,*_=pools();data={}
    for tag in ['fit01',stage]:
        auditdir=b/('audit_'+tag)
        v=read(auditdir/'passed.json');assert v['passed'] and v['n']==19
        d=b/tag/'result';done=read(d/'done.json')
        for key in v['tags']:
            f=d/(key+'.jsonl');assert digest(f)==done['hashes'][f.name]
            data[key]=rows(f)
    assert len(data)==13;blind(o,hold,data)
if __name__=='__main__':{'audit':audit,'mix':mix}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
