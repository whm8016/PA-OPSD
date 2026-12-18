"""Group-blind matching and paired scoring. Count all 34 learners per intervention."""
from .paths import *
def collect(b):
    old=rows(b/'paths01/labeled.jsonl')
    marks={}
    for r in old:
        assert r['key']==key(r['i'],r['text'])
        if r['key'] in marks:assert marks[r['key']][0]==r['code']
        marks[r['key']]=[r['code'],r['note']]
    raw={}
    for phase in ['probe01','drop01']:
        audit=b/('audit_probe02' if phase=='probe01' else 'audit_'+phase)
        assert read(audit/'passed.json')['passed']
        people=rows(b/'source01/people.jsonl')
        for v in rows(audit/'generated.jsonl'):
            i=v['i']
            assert (v['name'],i) not in raw
            raw[v['name'],i]=dict(**v,key=key(i,v['text']))
        for tag in {row['name'] for row in rows(audit/'generated.jsonl')}:
            for t,r in zip(people,rows(b/phase/'result'/(tag+'.jsonl')),strict=True):
                assert raw[tag,t['i']]['text']==r['content'] and t['id']==r['id'] and t['prompt']==r['prompt']
    assert len(raw)==340
    unseen={v['key']:dict(i=v['i'],text=v['text'],key=v['key']) for v in raw.values() if v['key'] not in marks}
    order=sorted(unseen)
    random.Random(1216).shuffle(order)
    order.sort(key=lambda tag:unseen[tag]['i'])
    blind=[dict(j=k,**unseen[h]) for k,h in enumerate(order,1)]
    return people,marks,raw,blind
def run(o,mode):
    o.mkdir()
    b=o.parent
    people,marks,raw,blind=collect(b)
    if mode=='blind':
        for row in blind:add(o/'blind.jsonl',row)
        print('new',len(blind),Counter(v['i'] for v in blind))
        write(o/'config.json',dict(entry=digest(__file__),n=len(blind),key=digest(o/'blind.jsonl') if blind else None))
        return
    assert mode in ('score','recheck')
    if blind:
        assert blind==rows(b/'blind01/blind.jsonl')
        for v,line in zip(blind,(b/'干预核对.txt').read_text('utf8').splitlines(),strict=True):
            j,c,note=line.split(' ',2)
            assert str(v['j'])==j and c in ['ok','A','AM','M','unclear'] and note
            marks[v['key']]=[c,note]
    if mode=='recheck':
        for line in (b/'归因复核.txt').read_text('utf8').splitlines():
            j,c,note=line.split(' ',2)
            v=blind[int(j)-1]
            assert v['j']==int(j) and c in ['A','M','AM','ok','unclear']
            marks[v['key']]=[c,note]
        write(o/'recheck.json',dict(labels=digest(b/'归因复核.txt')))
    for v in raw.values():
        c,note=marks[v['key']]
        v.update(code=c,note=note)
        add(o/'labeled.jsonl',v)
    qids={t['i']:t['current'] for t in people}
    offsets=read(b/'drop01_in/manifest.json')['arms'][1:]
    assert len(offsets)==len(set(offsets))==8
    summary={};byrole=defaultdict(Counter)
    for tag in ['parent','full']+['omit'+str(i) for i in offsets]:
        items=[raw[tag,i] for i in qids]
        summary[tag]=dict(n=len(items),status=Counter(status(r) for r in items),marks=Counter(r['code'] for r in items),
             missing_first=[r['i'] for r in items if not r['first']],limit=[r['i'] for r in items if r['limit']])
        assert len(items)==34
        if tag.startswith('omit'):
            omit=int(tag[4:]);changes=[];same=[];diff=[]
            for i,qid in qids.items():
                a,c=raw['full',i],raw[tag,i]
                role='own' if omit==i else 'peer' if qids[omit]==qid else 'other'
                before,after=status(a),status(c)
                byrole[role][before+'_'+after]+=1
                add(o/'pairs.jsonl',dict(omit=omit,i=i,role=role,before=before,after=after,full=a['key'],alt=c['key']))
                if role=='peer':same.append(i)
                if a['key']!=c['key']:diff.append(i)
                if before!=after:changes.append([i,before,after])
            assert len(same)==1
            summary[tag].update(peer=same[0],changes=changes,diff=diff)
        print(tag,summary[tag]['status'],summary[tag].get('peer'),summary[tag].get('changes'),raw[tag,110]['code'],raw[tag,149]['code'])
    print(dict(byrole))
    write(o/'counts.json',dict(summary=summary,roles=dict(byrole),entry=digest(__file__),marks=digest(b/'干预核对.txt') if blind else None))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
