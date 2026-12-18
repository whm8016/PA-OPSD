"""Do old next-token preference labels survive a new continuation from another trained adapter?"""
from .bank import *
from collections import Counter
def run(o):
    o.mkdir()
    tags=['omit'+str(x) for x in read(B/'drop01_in/manifest.json')['arms'] if x is not None]
    points=read(B/'probe01_in/pairs.json')
    assert digest(B/'probe01_in/pairs.json')==read(B/'probe01_in/manifest.json')['files']['pairs.json']
    assert len(points)==20 and len({x['i'] for x in points})==20
    cand={t['i']:t for t in points}
    people=rows(B/'drop01_in/train.jsonl')
    old=rows(B/'source01/raw.jsonl')
    assert digest(B/'source01/raw.jsonl')==read(B/'source01/config.json')['files']['raw.jsonl']
    seen={v['key'] for v in old if v['arm'] in ['capture02','phase01','phase02','phase03']}
    known=read(B/'source01/prior.json')
    for x in points:
        a,n=[next(t for t in old if t['key']==x[k]) for k in ['p','n']]
        assert a['i']==x['i']==n['i'] and a['key'] in seen and n['key'] in seen
        assert known[x['p']][0]=='ok' and known[x['n']][0] in ('M','A','AM','MA')
        assert commonprefix([a['tokens'],n['tokens']])==x['prefix']
        assert a['tokens'][x['j']]==x['win'] and n['tokens'][x['j']]==x['lose']
    marks={(v['i'],v['name']):v for v in rows(B/'impact02/labeled.jsonl')}
    pool=[]
    for name in tags:
        f=B/'drop01/result'/(name+'.jsonl')
        assert digest(f)==read(f.parent/'done.json')['hashes'][f.name]
        for t,y in zip(people,rows(f),strict=True):
            assert all(t[k]==y[k] for k in ['id','prediction','prompt'])
            i=t['i']
            if i not in cand:continue
            v=marks[i,name];assert v['text']==y['content']
            x=cand[i];j=x['j'];line=y['tokens']
            if line[:j]!=x['prefix'] or len(line)<=j:side='miss'
            elif line[j]==x['win']:side='win'
            elif line[j]==x['lose']:side='lose'
            else:side='other'
            rec=dict(i=i,key=v['key'],question=x['q'],name=name,side=side,label=v['code'],ok=v['code']=='ok',new=v['key'] not in seen,
               raw=v['text'],note=v['note'],source_good=x['p'],source_bad=x['n'])
            pool.append(rec);add(o/'outcomes.jsonl',rec)
    assert len(pool)==160
    unique=list({v['key']:v for v in pool}.values())
    report={}
    for name,z in [('all',pool),('unique',unique),('new',[v for v in unique if v['new']])]:
        counts={}
        for side in ('miss','other','win','lose'):
            sub=[v for v in z if v['side']==side]
            counts[side]=dict(n=len(sub),ok=sum(t['ok'] for t in sub),unclear=sum(t['label']=='unclear' for t in sub),people=len(set(t['i'] for t in sub)))
        report[name]=counts;print(name,counts)
    write(o/'report.json',report)
if __name__=='__main__':run(Path(sys.argv[1]))
