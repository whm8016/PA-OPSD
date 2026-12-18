"""Selection from response text, public references and the two locked reward readouts."""
from pathlib import Path
from collections import defaultdict
import sys,math
from ..step_guard.learn import BASE as PRIOR,verify,read,load,save,sha,digest,PACK
from ..step_guard.choose import eligible
from ..step_guard.extend import BRIDGE,ARMS
from ..lesson_rank.pack import extract,write,NAMES

BASE=PRIOR.parent/'dual_read_20261216_r1'
ORDER=('dual','math','ped','ungated','loose','on_math','on_ped')
PAIRS={'old':(2,3),'hint':(6,7),'blank':(8,9)}

def wins(scores,allowed,i):
    return sum(int(scores[i]>scores[j])*2+int(scores[i]==scores[j]) for j in allowed if i!=j)
def best(allowed,m,p,h,origin,gate):
    pool=[i for i in allowed if not gate or (m[i]>m[origin] and p[i]>p[origin])]
    if not pool:return origin
    def key(i):
        a,b=wins(m,allowed,i),wins(p,allowed,i)
        return (-min(a,b),-a-b,-p[i],-m[i],h[i])
    return min(pool,key=key)
def top(s,allowed,h,origin):
    return min(allowed,key=lambda i:(-s[i],i!=origin,h[i]))
def select(refs,m,p,h,origin=0):
    allowed=[i for i in range(len(refs)) if refs[i]==refs[origin]]
    main=best(allowed,m,p,h,origin,True)
    use=dict(dual=main,math=top(m,allowed,h,origin),ped=top(p,allowed,h,origin),
             ungated=best(allowed,m,p,h,origin,False),loose=best(range(len(refs)),m,p,h,origin,True))
    options=[i for i in allowed if i!=origin] if main!=origin else [origin]
    use.update(on_math=top(m,options,h,origin),on_ped=top(p,options,h,origin))
    assert tuple(use)==ORDER
    return dict(choices=use,allowed=allowed,pool=options)
def pairvote(m,p):
    a=int(m[1]>m[0])-int(m[1]<m[0])
    b=int(p[1]>p[0])-int(p[1]<p[0])
    return dict(vote='same' if a==b and a else 'split' if a*b<0 else 'tie',
                math=a,ped=b,dual=int(a==b==1))

def features(path):
    done=verify(path)
    assert done['n']==860 and done['signature']==verify(BASE/'probe01')['signature']
    cfg=load(path/'config.json')
    assert cfg['api']==cfg['updates']==0 and cfg['code'][str(BASE/'预案.md')]==sha(BASE/'预案.md')
    assert all(sha(Path(k))==v for k,v in cfg['code'].items())
    ped=read(path/'rows.jsonl')
    data=defaultdict(dict)
    for group,n,off in [('encode01',6,0),('transfer01',4,6)]:
        d=PRIOR/group/'dev'
        verify(d)
        for z,t in zip(read(d/'input.jsonl'),read(d/'rows.jsonl'),strict=True):
            if z['image']:continue
            idx=z['i']+off
            assert 0<=z['i']<n and idx not in data[z['j']]
            assert t['indices'][-1]+1==len(t['tokens']) and t['tokens'][-1]==198
            data[z['j']][idx]=dict(digest=z['digest'],math=t['logits'][-1],q=z['q'],id=z['id'])
    assert len(data)==86 and all(len(s)==10 for s in data.values())
    for r,t in zip(ped,read(path/'input.jsonl'),strict=True):
        assert all(r[k]==t[k] for k in ['group','j','i','digest'])
        assert len(t['tokens'])==r['count'] and t['tokens'][-1]==r['last']==198
        ix=r['i']+(6 if r['group']=='transfer01' else 0)
        z=data[r['j']][ix]
        assert z['digest']==r['digest'] and 'ped' not in z and math.isfinite(r['value']) and math.isfinite(z['math'])
        z['ped']=r['value']
    return data
def inputs():
    pub=read(PACK/'public.jsonl')
    assert sha(PACK/'public.jsonl')==load(PACK/'manifest.json')['dev']=='d446a1f9abf4fd62a00f04c0080fc9836d157b7c5a3df365df8086c544d8d4bb'
    assert len(pub)==len({x['id'] for x in pub})==140
    extra=[read(BRIDGE/a/'responses.jsonl') for a in ARMS]
    for j,z in enumerate(pub):
        assert all(z['id']==a[j]['id'] for a in extra)
        q=extract(z['public'])[0]
        texts=z['texts']+[a[j]['content'] for a in extra]
        assert len(texts)==10
        keep,flags,blind=eligible(z['public'],texts)
        yield dict(j=j,id=z['id'],qid=q,image=blind,flags=flags,h=list(map(digest,texts))),texts

def lock():
    files=[Path(__file__),BASE/'预案.md',BASE/'复核约定.md',BASE/'ped02/done.json',
           PRIOR/'encode01/dev/done.json',PRIOR/'transfer01/dev/done.json',
           PACK/'public.jsonl',*(BRIDGE/a/'responses.jsonl' for a in ARMS),
           Path(__file__).parents[2]/'tutor_repair/task.py']
    return {str(p):sha(p) for p in files}
def run(out):
    out.mkdir()
    meta=lock()
    data=features(BASE/'ped02')
    rows=[]
    for z,texts in inputs():
        j=z['j'];blind=z['image']
        assert blind==(j not in data)
        if blind:
            z['multi']=[dict(choices={a:i for a in ORDER},allowed=[i],pool=[i]) for i in range(6)]
            z['pairs']={}
        else:
            assert all(s.strip() for s in texts)
            values=[data[j][k] for k in range(10)]
            assert all(v['q']==z['qid'] and v['id']==z['id'] for v in values)
            assert z['h']==[v['digest'] for v in values]
            m=z['math']=[v['math'] for v in values]
            p=z['ped']=[v['ped'] for v in values]
            refs=[v['refs'] for v in z['flags'][:6]]
            z['multi']=[select(refs,m,p,z['h'],i) for i in range(6)]
            z['pairs']={k:pairvote([m[i],m[l]],[p[i],p[l]]) for k,(i,l) in PAIRS.items()}
        rows.append(z)
    assert lock()==meta
    write(out/'choices.jsonl',rows)
    counts={k:sum(r['multi'][0]['choices'][k]!=0 for r in rows) for k in ORDER}
    save(out/'done.json',dict(files=meta,counts=counts,n=len(rows),hashes={'choices.jsonl':sha(out/'choices.jsonl')}))
    print(counts)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
