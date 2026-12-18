"""Freeze candidate choices before opening any ratings or developer mathematics labels."""
from .learn import *
from ..lesson_rank.pack import NAMES,write,extract
from ...tutor_repair.task import status

def values(models,x,r,last,texts):
    out=dict(minimum=r,last=last,short=-np.array(list(map(len,texts)),dtype=float))
    for k,model in models.items():
        a=model['alpha']
        out[k]=a*(x@model['mix'])/model['mix_scale']+(1-a)*r/model['raw_scale']
        if k=='main':out['head']=x@model['head']/model['head_scale']
    assert all(np.isfinite(v).all() for v in out.values())
    return out

def pick(s,texts,keep):
    assert 0 in keep
    return min(keep,key=lambda i:(-s[i],i!=0,digest(texts[i])))
def eligible(public,texts):
    flags=[status({'public':public},s) for s in texts]
    refs=[f['refs'] for f in flags]
    exact=[i for i,t in enumerate(texts) if i==0 or t.strip() and refs[i]==refs[0]]
    blind='image_' in public[1]['content'].split('\n知识点:')[0]
    return [0] if blind else exact,flags,blind

def run(out,key):
    out.mkdir()
    d=BASE/'encode01'
    train=BASE/'fit01'
    assert key in ('edit','dev')
    meta=verify(train)
    assert not meta['small'] and meta['features']==sha(d/'train/done.json') and meta['plan']==sha(BASE/'训练约定.md')
    assert meta['code']==sha(Path(__file__).with_name('learn.py'))
    lock=dict(code=sha(Path(__file__)),key=key,fit=sha(train/'done.json'),features=sha(d/key/'done.json'),
              reader=sha(Path(__file__).parents[2]/'tutor_repair/task.py'),api=0)
    models={k:dict(np.load(train/name/'model.npz',allow_pickle=False)) for k,name in [('main','real'),('random','random')]}
    info,x,r,last=features(d/key)
    if key=='dev':
        done=verify(d)
        assert load(d/'config.json')['lock']==done['lock']==load(BASE/'probe02/done.json')['lock']
        assert load(d/'config.json')['n']==done['n']==1083
        lock['done']=sha(d/'done.json')
        path=PACK/'public.jsonl'
        assert sha(path)==load(PACK/'manifest.json')['dev']=='d446a1f9abf4fd62a00f04c0080fc9836d157b7c5a3df365df8086c544d8d4bb'
        assert load(PACK/'manifest.json')['names']==NAMES
    else:path=REV/'dev.jsonl'
    lock['input']=sha(path)
    pub=read(path)
    n=6 if key=='dev' else 3
    assert len(pub)==(140 if key=='dev' else 38)
    assert len(info)==n*len(pub)
    flat=[t for z in pub for t in z['texts']]
    assert all(z['split']==key and z['j']==i//n and z['id']==pub[i//n]['id'] and z['i']==i%n and z['digest']==digest(flat[i]) for i,z in enumerate(info))
    pred=values(models,x,r,last,flat)
    choices=[]
    for i,z in enumerate(pub):
        q,_=extract(z['public'])
        assert q==info[n*i]['q']
        score={k:s[i*n:(i+1)*n].tolist() for k,s in pred.items()}
        row=dict(id=z['id'],qid=q,j=i,score=score)
        if key=='dev':
            texts=z['texts']
            assert len(set(texts))==6
            allowed,flags,image=eligible(z['public'],texts)
            assert info[n*i]['image']==image
            use={k:pick(s,texts,allowed) for k,s in score.items()}
            use['all']=pick(score['main'],texts,list(range(n)))
            use['noimage']=0 if image else use['all']
            use['parent']=0
            row.update(eligible=allowed,image=image,flags=flags,choice=use,selected=texts[use['main']])
            for k,j in use.items():
                if k not in ('noimage','all'):assert flags[0]['refs']==flags[j]['refs'] and (not image or j==0)
        choices.append(row)
    write(out/'choices.jsonl',choices)
    if key=='edit':
        stats={k:dict(orig=rate(z[:,0]),word=rate(z[:,1]),both=int((z.min(1)>0).sum())) for k,s in pred.items() for z in [differences(s)]}
    else:
        stats={k:sum(z['choice'][k]!=0 for z in choices) for k in choices[0]['choice']}
        assert sum(z['image'] for z in choices)==54 and sum(len(z['eligible'])>1 for z in choices)==81
        expected=features(BASE/'probe02/dev')
        assert np.array_equal(expected[1],x[6:8]) and np.array_equal(expected[2],r[6:8])
    save(out/'stats.json',stats)
    save(out/'done.json',dict(**lock,hashes={f.name:sha(f) for f in out.iterdir()}))
    print(key,stats)

if __name__=='__main__':run(BASE/sys.argv[2],sys.argv[1])
