from .build import *
from ..tutor_repair.task import status
from ..tutor_branch.source import truth
import math,random,hashlib
def replay_state(t,v):
    matched=[j for j,r in enumerate(t['traces']) if v['tokens'][:len(r['prefix'])+len(r['step'])]==r['prefix']+r['step']]
    assert len(matched)<=1
    return ('known_good' if matched==[0] else 'known_bad') if matched else 'other'
def verify_output(t,v,tok,limit):
    assert all(v[k]==t[k] for k in ('id','prompt','prediction'))
    facts(t)
    assert all(u['content'] in tok.decode(v['prompt']) for u in t['public'])
    assert len(v['tokens'])<=limit and tok.decode(v['tokens'])==v['content']
    assert all(v[k]==u for k,u in status(t,v['content']).items())
def audit(o,stage):
    o.mkdir();b=o.parent;root=b/stage;d=root/'result';src=b/(stage+'_in')
    ret=read(root/'returned.json')
    assert ret['rc']=='0' and ret['sha']==digest(root/'return.tar')
    m,c,done=read(src/'manifest.json'),read(d/'config.json'),read(d/'done.json')
    assert done['frozen'] and done['arms']==m['arms'] and done['entry']==digest(root/'worker.py')
    assert m['plan']==c['plan']==digest(b/'预注册.md')
    assert m['seed']==c['seed']==1216 and m['parent']==c['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    assert c['base']==read(LAST/'trial01/result/config.json')['base']
    assert done['generation']==dict(replay=12,train=8,dev=12,scan=80,reply=192)
    assert c['stage']==m['stage']==stage and c['input']==digest(src/'manifest.json')
    assert c['lr']==m['lr']==1e-5 and c['code'][0]==digest(root/'engine.py')==digest(LAST/'trial01/engine.py')
    for parent,hs in ((src,m['files']),(root,m['code']),(d,done['hashes'])):
        for f,h in hs.items():assert digest(parent/f)==h
    for f,h in m['files'].items():assert digest(b/'bank03'/f)==h
    tok=Tokenizer.from_file(str(TOK));short=m['kind']=='short'
    ts=rows(src/'train.jsonl');dev=rows(src/'dev.jsonl')[:12 if short else 24]
    by={v['i']:v for v in ts}
    def check(name,people,limit=192):
        out=rows(d/(name+'.jsonl'))
        for t,v in zip(people,out,strict=True):verify_output(t,v,tok,limit)
        return out
    if short:
        replay=rows(src/'replay.jsonl')
        assert [t['expected'] for t in replay]==[x['tokens'] for x in check('restore',replay)]
    origin=check('base_round1',ts,80)
    base=check('base_dev',dev)
    shared=(d/'fork.json').is_file()
    assert shared==(stage not in ('short02','fit01'))
    if not short:
        prior=b/('short03' if shared else 'short02')/'result'
        assert base[:12]==rows(prior/'base_dev.jsonl')
        assert origin==rows(prior/'base_round1.jsonl')
    grad=rows(d/'grad.jsonl');steps=rows(d/'steps.jsonl');obs=rows(d/'feedback.jsonl')
    if shared:
        fork=read(d/'fork.json')
        assert len(fork['sha'])==64
        if short:
            q0=read(d/'restore_check.json')
            assert q0['match'] and q0['sha']==fork['sha'] and fork['steps']==1
        else:
            assert fork['steps']==2
            for tag in ('static','shadow'):
                x0=read(d/(tag+'_inherits.json'))
                assert x0==dict(fork,source='live')
            assert read(d/'shadow.json')==dict(read(d/'static_end.json'),match=True)
            for j in (2,3):
                assert check(f'static_round{j}',ts,80)==check(f'shadow_round{j}',ts,80)
            # Each arm consumes the same saved state after the first round.
            # Do not create duplicate steps on disk.
            for data in [grad,steps,obs]:
                inherited=[dict(v,tag='static') for v in data if v['tag']=='live' and v.get('step',2*v.get('rnd',0))<=2]
                def tail(tag):
                    return [{k:v for k,v in r.items() if k!='tag'} for r in data if r['tag']==tag]
                assert tail('shadow')==tail('static') and tail('static')
                data[:]=inherited+[v for v in data if v['tag']!='shadow']
    n=1 if short else 6
    assert len(steps)==n*len(m['arms']) and len(grad)==len(steps)*4 and len(obs)==m['rounds']*len(m['arms'])
    result={};argmax=[];xs=[]
    for arm in m['arms']:
        a=read(d/(arm+'_receipt.json'))
        assert a['steps']==n and a['delta']>0 and a['frozen']
        times=[t for t in obs if t['tag']==arm]
        plan=list(by)*3
        if arm=='pool':random.Random(1216).shuffle(plan)
        old={};first=None
        for j,z in enumerate(times,1):
            assert z['rnd']==j
            current=origin if j==1 else check(f'{arm}_round{j}',ts,80)
            states={str(t['i']):replay_state(t,r) for t,r in zip(ts,current,strict=True)}
            assert z['observed']==states
            coef={k:dict(known_bad=2.,known_good=.5,other=1.)[v]+(old.get(k)=='known_good' and v!='known_good') for k,v in states.items()}
            if j==1:first=coef
            if arm!='live':coef={k:1 for k in states} if arm=='ce' else first
            assert all(math.isclose(z['weights'][k],8*v/sum(coef.values())) for k,v in coef.items())
            old=states
        ss=[x for x in steps if x['tag']==arm]
        assert len(ss)==n and len(times)==m['rounds'] and len(a['rounds'])==m['rounds']
        plus=neg=0
        for j,r in enumerate(ss):
            assert r['step']==j+1 and r['round']==j//2+1 and r['people']==plan[j*4:j*4+4]
            assert r['grad']>0 and r['delta']>0 and r['lr']==1.e-5
            logs=[x for x in grad if x['tag']==arm and x['step']==j+1]
            assert [x['i'] for x in logs]==r['people']
            for x in logs:
                i=x['i'];a0,p,q0=x['nll']
                expected=a0 if arm=='ce' else a0+.25*sum(math.log1p(math.exp(a0-u)) for u in (p,q0))
                assert abs(x['loss']-expected)<1.e-5 and math.isclose(x['scale']*4,times[j//2]['weights'][str(i)])
                assert x['err']<2e-6
                if x['shift'] is not None:argmax.append(x['shift'])
                for k,(labels,g,t) in enumerate(zip(x['labels'],x['grad'],by[i]['traces'],strict=True)):
                    assert [v for v in labels if v>=0]==t['step']
                    assert all(v==0 for l,v in zip(labels,g,strict=True) if l<0)
                    assert (sum(g)>0)==(not k or arm!='ce')
                    if k==0:plus+=len(t['step'])
                    elif arm!='ce':neg+=len(t['step'])
            assert abs(sum(x['loss']*x['scale'] for x in logs)-r['loss'])<1.e-6
        tr=check(arm+'_train',ts);out=check(arm+'_dev',dev)
        for typ,items,vs in [('train',ts,tr),('dev',dev,out)]:
            for t,r in zip(items,vs,strict=True):xs.append((typ,arm,t,r))
        result[arm]=dict(delta=a['delta'],sha=a['sha'],plus=plus,negative=neg,steps=n,after=ss[0]['after'],before=next(x['loss'] for x in grad if x['tag']==arm))
    assert len(argmax)==len(m['arms']) and max(argmax)<2.5
    if not short:
        first=lambda arm:[(t['loss'],t['delta'],t['grad']) for t in steps if t['tag']==arm][:2]
        assert first('live')==first('static')
        assert rows(d/'live_round2.jsonl')==rows(d/'static_round2.jsonl')
        assert rows(d/'live_round2.jsonl')!=[] and len(dev)==24
    xs.extend(('dev','base',t,v) for t,v in zip(dev,base,strict=True))
    for typ,arm,t,v in xs:
        y=v['content']
        add(o/'raw.jsonl',dict(typ=typ,arm=arm,i=t['i'],q=facts(t)[0],text=y,limit=len(v['tokens'])>=192,template=bool(truth(t,y)),empty=not y.strip()))
    summary=dict(stage=stage,passed=True,short=short,shared=shared,arms=result,shift=max(argmax),err=max(x['err'] for x in grad),api=0,plan=m['plan'],raw=digest(o/'raw.jsonl'),n=len(xs))
    write(o/'passed.json',summary);print(summary)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
