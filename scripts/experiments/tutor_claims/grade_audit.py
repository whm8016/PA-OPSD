"""Descriptive audit only. Deduplicate the same student and text before matching grades."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,statistics
from ..tutor_repair.task import digest,read,rows,write,add

def run(o,out):
    out.mkdir()
    src=o/'archive01'
    ann=read(o/'codes.json')
    assert ann['sha256']==digest(src/'inspect.jsonl')
    labels={}
    for k in ['direct','pronoun','mastery','acknowledge','other']:
        for i in ann[k]:
            assert i not in labels
            labels[i]=k
    response=rows(src/'responses.jsonl')
    audits=rows(src/'inspect.jsonl')
    byrow=defaultdict(list)
    for i,a in enumerate(audits):
        code=labels.get(i,ann['otherwise'])
        if code in ['direct','pronoun']:assert '做对' in a['line']
        if code=='praise': assert any(w in a['line'] for w in ['棒','出色','特别好']),i
        byrow[a['row']].append(dict(index=i,code=code,num=a['num'],excerpt=a['line']))
    groups=defaultdict(list)
    for j,rs in byrow.items():
        r=response[j-1]
        assert r['row']==j
        grades=[s['score'] for s in r['sources'] if s['score']]
        ways={s['code'] for s in rs}
        for t in rs:
            ev=r['mentions'][t['num']]
            assert ev['state']=='wrong'
            t.update(old=ev['old'],visible=ev['in_card'])
        level=next(k for k in ('direct','pronoun','acknowledge','praise','mastery','other') if k in ways)
        val=[s['content_scores']['history_score'] for s in grades]
        result=dict(row=j,i=r['i'],qid=r['qid'],level=level,events=rs,history=val[0] if val else None,
                    hist_all=val,sources=[s['path'] for s in r['sources']],content=r['text'],
                    reason=grades[0]['reason'] if val else '')
        for key in [level,'all']+(['explicit_or_anaphora'] if level in ['direct','pronoun'] else []):
            groups[key].append(result)
        add(out/'checked.jsonl',result)
    summary={}
    for k,group in groups.items():
        seen=[x for x in group if x['history']!=None]
        summary[k]=dict(n=len(group),students=len({x['i'] for x in group}),questions=len({x['qid'] for x in group}),
                        visible=sum(any(e['visible'] for e in x['events']) for x in group),
                        scored=len(seen),hist=dict(Counter(x['history'] for x in seen)),high=sum(x['history']>=4 for x in seen),
                        ge3=sum(x['history']>=3 for x in seen),high_all=sum(min(x['hist_all'])>=4 for x in seen),
                        high_any=sum(max(x['hist_all'])>=4 for x in seen),student_high=len({x['i'] for x in seen if x['history']>=4}))
        print(k,summary[k])
    write(out/'summary.json',summary)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
