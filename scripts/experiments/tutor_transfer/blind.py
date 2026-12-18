"""Blind model labels and retain each pupil and every emission, including failures."""
from .lessons import *
from .exposure import elements,exposed,hits
import hashlib
from collections import Counter
ARMS=('parent','live','frozen','once','replay')

def populations(root):
    panel=root/'panel01'
    data=rows(panel/'train.jsonl')
    dev=rows(panel/'dev.jsonl')
    pairs=rows(PRE/'panel01/dev_pairs.jsonl')
    ids={v[k] for v in pairs for k in ('yes','no') if v['current'] in ('1352','3816','441','4144')}
    ext={v['i'] for v in rows(panel/'union.jsonl') if not v['old'] and not v['history_seen'] and 'image_' not in elements(dev[v['i']-1])[0]}
    assert (len(ids),len(ext),len(ids|ext|{105}))==(15,49,62)
    for n,t in enumerate(data):
        if t['role']=='confirm':yield 'train',n,t,['confirm']+(['unread'] if n>=12 else [])
    for n,t in enumerate(dev):
        i=t['i']
        yield 'dev',n,t,['all']+(['transfer'] if i in ids|ext|{105} else [])+(['extra'] if i in ext else [])+(['old'] if i in ids|{105} else [])

def prepare(out,end,fit):
    out.mkdir()
    root=out.parent
    paths={'parent':(check(root/'capture02')/'initial.jsonl',PRE/'fit01/result/live3_dev.jsonl')}
    for name in ARMS[1:]:
        src=check(root/(end if name=='live' else fit))
        paths[name]=tuple(src/(name+'_'+split+'.jsonl') for split in ('train','dev'))
    assert digest(paths['parent'][1])==read(PRE/'fit01/result/done.json')['hashes']['live3_dev.jsonl']
    pop=list(populations(root))
    batch={};joined=[]
    for name in ARMS:
        train,dev=map(rows,paths[name])
        assert len(train)==68 and len(dev)==140
        for split,n,t,sets in pop:
            v=(train if split=='train' else dev)[n]
            assert v['prompt']==t['prompt'] and v['id']==t['id'] and v['prediction']==t['prediction']
            text=v['content']
            key=hashlib.sha256((t['id']+'\n'+text).encode()).hexdigest()
            if len(sets)>1 or split=='train':
                cur,*hist=elements(t)
                refs=re.findall(r'\[(\d+)\]',text)
                cited=[x for x in hist if q(x) in refs]
                batch[key]=dict(key=key,i=t['i'],panel=split,cur=cur,hist=cited,text=text)
            joined.append(dict(key=key,i=t['i'],q=facts(t)[0],panel=split,sets=sets,arm=name,first=bool(truth(t,text)),limit=len(v['tokens'])==192))
    order=sorted(batch)
    random.Random(1216).shuffle(order)
    order.sort(key=lambda k:(batch[k]['panel']=='dev',batch[k]['i']))
    for j,key in enumerate(order,1):add(out/'review.jsonl',dict(j=j,**batch[key]))
    write(out/'links.json',joined)
    write(out/'config.json',dict(source={k:[digest(v) for v in fs] for k,fs in paths.items()},code=digest(__file__)))
    print(len(order),Counter(v['panel'] for v in batch.values()))
if __name__=='__main__':prepare(Path(sys.argv[1]),*sys.argv[2:])
