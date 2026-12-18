"""Exploratory fixed-prefix effects, aggregated by student. No binary proxy score."""
from .source import *
from statistics import mean
from collections import defaultdict
from ..tutor_admit.assess import p_exact
from ..tutor_admit.progress import ledger
def summarize(o,matrix,probe):
    b=o.parent;d=b/probe;o.mkdir()
    z=read(d/'done.json')
    assert z['steps']==0 and z['restored'] and z['sha']==digest(d/'prob.jsonl')
    observed=rows(b/matrix/'eligibility.jsonl')
    bank=rows(d/'prob.jsonl')
    keys={(x['model'],x['j'],x['kind']):x['p'] for x in bank}
    assert len(bank)==len(keys)==z['n']
    people={x['i'] for x in observed if x['valid']}
    report=dict(valid=sum(x['valid'] for x in observed),actual=sum(x['match'] for x in observed),n=len(people))
    effects=defaultdict(list)
    for i in sorted(people):
        js=[x['j'] for x in observed if x['valid'] and x['i']==i]
        for model in ('joint42','live3'):
            vals={k:mean(keys[model,j,k] for j in js) for k in ('public','cue','note','both')}
            vals.update(cue_only=vals['cue']-vals['public'],note_given_cue=vals['both']-vals['cue'],
                        cue_given_note=vals['both']-vals['note'],note_only=vals['note']-vals['public'],
                        interaction=vals['both']-vals['cue']-vals['note']+vals['public'])
            for k,v in vals.items():effects[model+'_'+k].append(v)
            add(o/'student.jsonl',dict(i=i,model=model,**vals))
    for k in ('public','cue','note','both'):
        effects['change_'+k]=[a-c for a,c in zip(effects['live3_'+k],effects['joint42_'+k],strict=True)]
    report['summary']={k:dict(avg=mean(v),positive=sum(x>0 for x in v),negative=sum(x<0 for x in v),lo=min(v),hi=max(v)) for k,v in effects.items()}
    write(o/'result.json',report)
    for k in ('joint42','live3','change'):
        print(k,[round(mean(effects[k+'_'+v]),5) for v in ('public','cue','note','both')])
    print(report['valid'],report['actual'])
if __name__=='__main__':
    if sys.argv[1]=='ledger':ledger(Path(sys.argv[2]))
    else:summarize(Path(sys.argv[1]),*sys.argv[2:])
