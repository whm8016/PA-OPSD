from ..math_weight.pack import PACK,BASE as PREV,read,load,write,save,prompt,sha,Path,sys,Tokenizer,TRAIN
from ...tutor_repair.task import split,date,H,q,facts
from datetime import datetime
import json
BASE=PREV.parent/'time_binding_20261216_r1'
KEYS=('original','swap','mirror','both')

def select(x):
    cur,c,_=split(x)
    _,good,bad=facts(x)
    if len(good)!=1:return
    h=c[H];ids=list(map(q,h));dt=lambda s:datetime.fromisoformat(date(s))
    gaps=[(dt(cur)-dt(t)).total_seconds() for t in h]
    same=[dt(cur).date()==dt(t).date() for t in h]
    assert all(g>0 for g in gaps)
    choices=[]
    for i,qi in enumerate(ids):
        if qi not in good or ids.count(qi)!=1:continue
        for j,qj in enumerate(ids):
            if qj not in bad or ids.count(qj)!=1 or same[i]==same[j]:continue
            pair=gaps[i],gaps[j]
            choices.append((not(min(pair)<3600 and max(pair)>=86400),i,j))
    if not choices:return
    loose,i,j=min(choices)
    return dict(i=i,k=j,right=ids[i],wrong=ids[j],strict=not loose,near=same[i],gaps=[gaps[i],gaps[j]])

def alter(x,view,tok):
    cur,c,tail=split(x);h=c[H];m=select(x);i,j=m['i'],m['k']
    orig=h.copy()
    if view in ('swap','both'):
        for l,r in [(i,j),(j,i)]:
            assert h[l].count(date(orig[l]))==1
            h[l]=orig[l].replace(date(orig[l]),date(orig[r]))
    if view in ('mirror','both'):h[i],h[j]=h[j],h[i]
    text="当前题\n"+cur+"\n学情记录\n"+json.dumps(c,ensure_ascii=False)+"\n预测诊断："+tail
    pub=[x['public'][0],dict(x['public'][1],content=text)]
    y=dict(x,public=pub,prompt=prompt(tok,pub))
    assert facts(y)==facts(x) and sorted(map(date,h))==sorted(map(date,orig))
    assert sorted(s.replace(date(s),'') for s in h)==sorted(s.replace(date(s),'') for s in orig)
    if view=='original':assert y==x
    return dict(y,**select(y))

def run(out):
    out.mkdir()
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    old=PREV/'clockpanel01'
    meta=load(old/'manifest.json')
    assert sha(old/'original.jsonl')==meta['files']['original.jsonl']
    orig=read(old/'original.jsonl')
    assert len(orig)==140
    items=[x for x in orig if select(x)]
    views={key:[alter(x,key,tok) for x in items] for key in KEYS}
    for a,b,c,d in zip(*views.values(),strict=True):
        assert a['near']==c['near']!=b['near']==d['near'] and a['i']==b['i']==c['k']==d['k']
        assert a['right']==b['right']==c['right']==d['right'] and len({tuple(t['prompt']) for t in (a,b,c,d)})==4
    for k,v in views.items():write(out/(k+'.jsonl'),v)
    save(out/'manifest.json',dict(views=KEYS,models=meta['models'],seed=1216,lr=0,plan=sha(BASE/'探针预案.md'),
        files={f.name:sha(f) for f in out.iterdir()},code=sha(Path(__file__)),n=len(items),strict=sum(t['strict'] for t in views['original'])))
    print(len(items),sum(t['strict'] for t in views['original']))
if __name__=='__main__':run(BASE/sys.argv[1])
