"""Shuffle and deduplicate within each student. Do not mix training and dev IDs."""
import random,re,sys,hashlib
from pathlib import Path
from ..tutor_repair.task import read,rows,write,add,digest,facts,split,H,q
from ..tutor_branch.source import truth
def collect(b,panel):
    if panel=='confirm':
        groups={'parent':('cycle01','parent'),'live':('cycle03','live')}
        groups.update({k:('static01',k) for k in read(b/'static01_in/manifest.json')['arms']})
        for j in range(1,4):
            for label,(stage,tag) in list(groups.items())+[
              ('before',('cycle0'+str(j),'previous' if j>1 else 'parent')),('after',('cycle0'+str(j),'live'))]:
                assert read(b/('audit_'+stage)/'passed.json')['passed']
                people=rows(b/'screen01/confirm.jsonl')[(j-1)*6:j*6]
                f=b/stage/'result'/f'{tag}_c{j}.jsonl'
                for t,v in zip(people,rows(f),strict=True):yield label,t,v
    else:
        assert panel=='dev'
        meta=read(b/'audit_eval01/passed.json')
        assert meta['passed']
        for tag,who in meta['used'].items():
            for t,v in zip(rows(b/'eval01_in/dev.jsonl'),rows(b/'eval01/result'/(who+'.jsonl')),strict=True):yield tag,t,v
def run(o,panel):
    b=o.parent;o.mkdir()
    data={};links=[]
    for label,t,v in collect(b,panel):
        assert t['prompt']==v['prompt'] and t['id']==v['id'] and t['prediction']==v['prediction']
        text=v['content'];i=t['i']
        h=hashlib.sha256((t['id']+'\n'+text).encode()).hexdigest()
        data[h]=dict(i=i,q=facts(t)[0],text=text,key=h)
        links.append(dict(i=i,q=facts(t)[0],arm=label,key=h,limit=len(v['tokens'])==192,first=bool(truth(t,text))))
    pool=list(data.values());random.Random(121612).shuffle(pool);pool.sort(key=lambda x:(x['q'],x['i']))
    for j,x in enumerate(pool,1):
        x['j']=j
        add(o/'blind.jsonl',x)
    for r in links:add(o/'link.jsonl',dict(r,j=data[r['key']]['j']))
    print(panel,len(pool),len(links))
    write(o/'config.json',dict(panel=panel,n=len(pool),source=digest(__file__),blind=digest(o/'blind.jsonl'),link=digest(o/'link.jsonl')))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
