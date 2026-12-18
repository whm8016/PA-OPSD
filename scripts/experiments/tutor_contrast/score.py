"""Paired, complete denominators. Only the recorded masked adjudication is read here."""
from pathlib import Path
import sys,statistics
from .plan import rows,read,write,add,digest,ASSIGN
ARMS='plain general single pair flip swap'.split()
def eligible(valid,records):
    main=[r for r in records if not r['boundary']]
    def total(arm):return sum(r['ok'] for r in main if r['arm']==arm)
    assert all(sum(r['arm']==a for r in main)==2 for a in ARMS)
    safe=all(not x['ok'] or y['ok'] for x in records for y in records
             if x['boundary'] and x['arm']=='plain' and y['i']==x['i'] and y['arm']=='pair')
    tests=dict(valid=valid,both=total('pair')==2,safe=safe)
    for a in ARMS[:3]:tests['beats_'+a]=total('pair')>total(a)
    return dict(tests,advance=all(tests.values()))
def run(o):
    o.mkdir();b=o.parent;d=b/'audit_trial02'
    cfg=read(d/'passed.json');notes=read(b/'skill_review.json')
    assert notes['sha']==digest(b/'trial02_in/skills.jsonl')==read(b/'audit_probe01/passed.json')['sha']
    assert digest(d/'blind.jsonl')==cfg['blind'] and digest(d/'links.jsonl')==cfg['links']
    marks=read(b/'validation_marks.json')
    texts={str(v['j']):v for v in rows(d/'blind.jsonl')}
    assert set(texts)==set(marks) and len(marks)==cfg['unique']
    allrows=[]
    for r in rows(d/'links.jsonl'):
        j=str(r['j']);code,reason=marks[j]
        assert r['key']==texts[j]['key'] and r['i']==texts[j]['i'] and reason
        flags=code.rstrip('+')
        assert flags=='O' or flags and set(flags)<=set('MAHDU')
        x=dict(r,ok=flags=='O',ground=code.endswith('+'),code=code,reason=reason,text=texts[j]['text'])
        add(o/'judgments.jsonl',x);allrows.append(x)
    assert len(allrows)==72 and {(r['i'],r['arm']) for r in allrows}=={(i,a) for ids in ASSIGN.values() for i in ids for a in ARMS}
    out=dict(api=0,review=digest(b/'skill_review.json'),marks=digest(b/'validation_marks.json'),script=digest(__file__))
    for group in ['main','boundary','all']:
        vals={}
        z=[r for r in allrows if group=='all' or r['boundary']==(group=='boundary')]
        for arm in ARMS:
            u=[r for r in z if r['arm']==arm]
            target={r['i']:r for r in z if r['arm']=='pair'}
            wins=[r['i'] for r in u if not r['ok'] and target[r['i']]['ok']]
            losses=[r['i'] for r in u if r['ok'] and not target[r['i']]['ok']]
            vals[arm]=dict(n=len(u),**{k:sum(r[k] for r in u) for k in ['ok','first','ground','limit']},
                errors={k:sum(k in r['code'] for r in u) for k in 'MAHDU'},
                pair_gain=wins,pair_loss=losses)
            if group=='all':vals[arm]['extra_mean']=statistics.mean(cfg['extra'][arm])
        out[group]=vals
        print(group,[(a,v['ok']) for a,v in vals.items()])
    out['gate']={str(i):eligible(notes[str(i)]['pair'][0],[r for r in allrows if r['source']==i]) for i in ASSIGN}
    write(o/'results.json',out)
    print('advance',[k for k,v in out['gate'].items() if v['advance']])
if __name__=='__main__':run(Path(sys.argv[1]))
