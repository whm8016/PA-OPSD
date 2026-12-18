from pathlib import Path
import sys,json
from ..tutor_repair.task import rows,read,q,date,split,H

def event(t):
    return dict(id=q(t),body=t.split('知识点:')[0].split('\n',1)[1].strip().replace('$$',''),
        time=date(t).replace('T',' '),result=t[-2:],skill=t.split('知识点: ')[-1].splitlines()[0])

def run(o,dest):
    prev=o.parent/'tutor_repair_20261216_r1'
    public=rows(o/'cross01/original.jsonl')
    data=rows(o/'cross01/dev.jsonl')
    students={x['id']:i for i,x in enumerate(public)}
    arms={k:rows(prev/f'content/{k}/responses.jsonl') for k in ('start','live','fixed')}
    checks=rows(o/'join01/checked.jsonl')
    meta=read(o/'cross01/metadata.json')['dev']
    sample=[]
    for num,(b,m) in enumerate(zip(data,meta,strict=True),1):
        pp=[]
        for case in b['cases']:
            now,card,tail=split(case)
            k=students[case['id']]
            assert all(x[k]['id']==case['id'] for x in arms.values())
            pp.append(dict(person=k+1,current=event(now),diagnosis=case['prediction'],prior=[event(z) for z in card[H]],
                orig=[event(z) for z in split(public[k])[1][H]],reply={n:z[k]['content'] for n,z in arms.items()}))
        sample.append(dict(pair=pp,num=num,topic=min(m['depth'])>=1))
    trace=[]
    from ..study_cards.classifier_content import unpack
    source=rows(o.parent/'gold_evidence_first/inputs_v1/dev_prompts.jsonl')
    for r in checks:
        if r['level'] not in ('direct','pronoun','acknowledge'):continue
        cur,history=unpack(source[r['i']-1])
        z=next(t for t in r['events'] if t['code']==r['level'])
        before=[p for p in history if q(p)==z['old']]
        assert len(before)==1 and before[0].endswith('错误') and date(before[0])<date(cur)
        trace.append(dict(i=r['i'],q=event(cur),prior=event(before[0]),history=r['history'],text=r['content'],
                  why=r['reason'],kind=r['level'],src=r['sources'][0]))
    trace.sort(key=lambda z:(z['kind']!='direct',-z['history'],z['i']))
    packed=json.dumps([sample,trace],ensure_ascii=False).replace('<','\\u003c')
    template=Path(__file__).with_name('evidence.html').read_text('utf8')
    with dest.open('x',encoding='utf8') as f:f.write(template.replace('/*DATA*/',packed))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
