"""Additional controls that separate the contrasts between three matched drafts."""
from .choose import *
def train_extra(out,small):
    out.mkdir()
    src=BASE/('probe02' if small else 'encode01')/'train'
    z,x,_,_=features(src)
    assert len(z)==(12 if small else 129)
    if not small:assert verify(BASE/'extra_short01')['code']==sha(Path(__file__))
    assert verify(BASE/'fit01')['code']==sha(Path(__file__).with_name('learn.py'))
    assert load(BASE/'fit01/real/report.json')['best']['reg']==.0001
    data=x.reshape(-1,3,x.shape[1])
    result={};w={}
    for key,a,b in [('fix_vs_word',1,2),('word_vs_original',2,0),('fix_vs_original',1,0)]:
        d=data[:,a]-data[:,b]
        model,proof=fit(d,.0001)
        result[key]=proof
        if not small:
            main=np.load(BASE/'fit01/real/model.npz')['mix']
            proof['cosine']=float((main@model)/(np.linalg.norm(main)*np.linalg.norm(model)))
        w[key]=model
    np.savez(out/'heads.npz',**w)
    save(out/'log.json',result)
    save(out/'done.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'来源对照.md'),input=sha(src/'done.json'),small=small,
         hashes={f.name:sha(f) for f in out.iterdir()}))
    print(result)

def choose(out,key):
    out.mkdir()
    model=BASE/'extra01'
    target=BASE/('freeze01' if key=='dev' else 'edit01')
    assert verify(model)['code']==sha(Path(__file__)) and verify(target)['code']==sha(Path(__file__).with_name('choose.py'))
    info,x,_,_=features(BASE/'encode01'/key)
    data=read(target/'choices.jsonl')
    pred={k:x@w for k,w in np.load(model/'heads.npz').items()}
    texts=read(PACK/'public.jsonl' if key=='dev' else REV/'dev.jsonl')
    n=6 if key=='dev' else 3
    result=[]
    for j,(rec,z) in enumerate(zip(data,texts,strict=True)):
        score={k:v[n*j:n*(j+1)].tolist() for k,v in pred.items()}
        assert rec['id']==z['id']==info[n*j]['id']
        selection={}
        if key=='dev':
            allowed,flags,image=eligible(z['public'],z['texts'])
            assert allowed==rec['eligible']
            selection={k:pick(s,z['texts'],allowed) for k,s in score.items()}
        result.append(dict(id=z['id'],score=score,choice=selection))
    write(out/'choices.jsonl',result)
    save(out/'done.json',dict(code=sha(Path(__file__)),primary=sha(target/'done.json'),model=sha(model/'done.json'),
                              hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':
    op,dest=sys.argv[1:]
    assert op in ('short','full','dev','edit')
    if op in ('dev','edit'):choose(BASE/dest,op)
    else:train_extra(BASE/dest,op=='short')
