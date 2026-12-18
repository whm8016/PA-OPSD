"""Decompose completed A responses without editing a single generated token."""
from collections import defaultdict
from statistics import mean
from .measure import interval
from .task import *
import sys

def compare_group(xs):
    seen=[r for r in xs if r['delta'] is not None]
    if not xs:return {}
    scores=[x['delta'] for x in seen]
    return dict(n=len(xs),observed=len(seen),win=sum(x>0 for x in scores),loss=sum(x<0 for x in scores),
        sum=sum(scores),avg=mean(scores) if scores else None,
        text_changed=sum(x['changed'] for x in xs),different_before_number=sum(x['early'] for x in xs),
        first_id_same=sum(x['stable'] for x in xs),reference_before=sum(x['ref0'] for x in xs),
        reference_after=sum(x['ref1'] for x in xs),prefix_tokens=mean(x['shared'] for x in xs))

def pre(z,cur):
    s=z['content']
    end=next((m.start(1) for m in REF.finditer(s) if m[1]!=cur),None)
    return s[:end] if end is not None else None

def work(o,out):
    out.mkdir()
    p=rows(o/'scores01/cases.jsonl')
    grades=rows(o/'content01/paired.jsonl')
    base=rows(o/'content/start/responses.jsonl')
    res={}
    for arm in ['live','fixed']:
        after=rows(o/f'content/{arm}/responses.jsonl')
        g=defaultdict(list)
        items=[]
        for x,before,new,score in zip(p,base,after,grades,strict=True):
            a=x['start']['A'];z=x[arm]['A']
            assert before['id']==new['id']==score['id']==x[arm]['id']
            state=('same' if a['first']==z['first'] else 'different') if a['hit'] and z['hit'] else (
                'repair' if z['hit'] else 'loss' if a['hit'] else 'neither')
            shared=0
            for l,r in zip(before['tokens'],new['tokens']):
                if l!=r:break
                shared+=1
            pref=pre(before,score['qid']);pref2=pre(new,score['qid'])
            f=a['first']
            switch=bool(f and not a['hit'] and f not in a['ambiguous'] and z['hit'])
            v=score['start'];w=score[arm]
            row=dict(i=x[arm]['i'],id=score['id'],q=score['qid'],state=state,
                trigger=switch,ref0=a['refhit'],ref1=z['refhit'],id0=f,id1=z['first'],hit0=a['hit'],hit1=z['hit'],
                shared=shared,early=bool(pref and pref2 and pref!=pref2),
                changed=before['content']!=new['content'],stable=f is not None and f==z['first'],
                delta=w['avg']-v['avg'] if w and v else None,
                base=v['avg'] if v else None,student=w['avg'] if w else None)
            add(out/(arm+'.jsonl'),row)
            items.append(row)
            for key in [state,'start_hit' if a['hit'] else 'start_other','switch' if switch else 'keep','all']:g[key].append(row)
        groups={k:compare_group(x) for k,x in g.items()}
        chosen=[t['student'] if t['trigger'] else t['base'] for t in items]
        total=[(t['delta'] if t['trigger'] else 0) for t in items]
        bounds=[sum((s if s is not None else j) for s in chosen)/140 for j in (1,5)]
        sel=[j for j,t in enumerate(total) if t is not None]
        eff=interval([total[j] for j in sel],[items[j]['q'] for j in sel])
        routed=dict(received=len(sel),bounds=bounds,change=eff['pp']/100,ci=[v/100 for v in eff['ci95']],
            n_extra=sum(x['trigger'] for x in items),first=sum(x['hit1'] if x['trigger'] else x['hit0'] for x in items),
            refs=sum(x['ref1'] if x['trigger'] else x['ref0'] for x in items))
        res[arm]=dict(groups=groups,routed=routed)
        print(arm,[(k,v['n'],v['sum']) for k,v in groups.items()],routed)
    write(out/'decomposition.json',res)
if __name__=='__main__':work(Path(sys.argv[1]),Path(sys.argv[2]))
