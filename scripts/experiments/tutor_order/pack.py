from .review import *
import re
ARMS=['history','math','fixed','live']
def material(t,x,tok):
    seq={k:tok.encode(v,add_special_tokens=False).ids for k,v in x.items()}
    spans={}
    for k,start in [('H',re.match(r'^旧题\[\d+\]你做[对错]了[，,]',x['H'])),('M',re.match(r'这道题',x['M']))]:
        if not start:return None
        offsets=tok.encode(x[k],add_special_tokens=False).offsets
        ids=[i for i,(l,r) in enumerate(offsets) if l>=start.end() and r<len(x[k])]
        if not ids or ids!=list(range(ids[0],ids[-1]+1)):return None
        spans[k]=[ids[0],ids[-1]+1]
    if not status(t,x['H']):return None
    for keys in ['HMQ','MHQ']:
        text=''.join(x[k] for k in keys)
        ids=tok.encode(text,add_special_tokens=False).ids
        if ids!=sum([seq[k] for k in keys],[]) or len(ids)>=192:return None
    return dict(t,seq=seq,parts=x,spans=spans)
def dataset(b):
    train,hold,_,_=pools()
    d=b/'review01';c=b/'compose02'
    assert read(d/'done.json')['sha']==digest(d/'answers.jsonl') and read(d/'config.json')['inputs']==digest(d/'jobs.jsonl')
    bank=composed(b,c.name);ok={}
    for u,j,w in zip(requests(b,c.name),rows(d/'jobs.jsonl'),rows(d/'answers.jsonl'),strict=True):
        assert u==j and j['k']==w['k']
        if w['ok']:
            check(w['value'],j)
            ok[w['k']]=w['value']
    veto=read(b/'veto.json')
    assert veto['before']==digest(b/'initial.json')
    valid=[];reasons={};tok=Tokenizer.from_file(str(TOK))
    for t in train+hold:
        i=t['i'];assert encode(t,'',tok)==t
        if i not in bank:reason='no_author'
        elif i not in ok:reason='no_review'
        elif not all(ok[i][k] for k in FLAGS):reason=' '.join(k for k in FLAGS if not ok[i][k])
        elif t in hold:reason='hold'
        elif str(i) in veto['exclude']:reason='veto'
        else:
            z=material(t,bank[i],tok)
            if z:valid.append(z);reason='available'
            else:reason='tokens'
        reasons[i]=reason
    valid.sort(key=lambda t:t['i']);random.Random(121729).shuffle(valid)
    seen=set();chosen=[]
    for t in valid:
        if facts(t)[0] in seen:continue
        chosen.append(t);seen.add(facts(t)[0])
    chosen=chosen[:min(16,len(chosen)//2*2)]
    assert len(chosen)>=8,(len(chosen),Counter(reasons.values()))
    return chosen,hold,reasons
def pack(o,mode):
    b=o.parent;o.mkdir();assert mode in ('read','short','train')
    train,hold,reasons=dataset(b)
    write(o/'eligible.json',reasons)
    for k,ts in [('train',train),('hold',hold)]:
        for t in ts:add(o/(k+'.jsonl'),t)
    origin=PRIOR/'fit01_in'
    assert digest(origin/'replay.jsonl')==read(origin/'manifest.json')['files']['replay.jsonl']
    shutil.copyfile(origin/'replay.jsonl',o/'replay.jsonl')
    prior={}
    if mode!='read':
        receipt=read(b/'audit_fit01/passed.json');assert receipt['passed']
        prior=receipt['initial']
    if mode=='train':
        assert len(set(prior.values()))==2 and read(b/'audit_fit04/passed.json')['passed']
    order=[]
    for j in range(1,4):
        ids=[t['i'] for t in train]
        random.Random(121730+j).shuffle(ids);order.append(ids)
    m=dict(stage=o.name.removesuffix('_in'),seed=1216,parent=digest(PRE/'weights01/live3/adapter_model.safetensors'),
      plan=digest(b/'训练设定.md'),pre=digest(b/'预注册.md'),veto=digest(b/'veto.json'),arms=dict.fromkeys(ARMS if mode=='train' else ['fixed','live'] if mode=='short' else []),
      mode=mode,order=order,lr=0 if mode=='read' else 1e-5,prior=prior,
      files={f.name:digest(f) for f in o.iterdir()},code={'worker.py':digest(HERE/'worker.py')})
    assert m['parent']==read(b/'binding.json')['parent']
    write(o/'manifest.json',m);print(len(train),len(hold),Counter(reasons.values()),m['order'][0])
if __name__=='__main__':pack(Path(sys.argv[1]),sys.argv[2])
