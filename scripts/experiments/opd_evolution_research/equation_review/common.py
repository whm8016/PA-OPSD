from pathlib import Path
import hashlib, json, re
from . import ROOT, DIR, ORIGIN, TOK
from ...study_cards.step_state.io import read, rows, lines, write, sha

def use(stage,name):
    assert re.fullmatch('[a-z0-9_]+',stage)
    d=ROOT/stage
    s=read(d/'status.json')
    assert s['status']=='done' and sha(d/name)==s['files'][name]
    return d/name

def prior(stage,name):
    d=ORIGIN/stage
    s=read(d/'status.json')
    assert s['status']=='done' and sha(d/name)==s['files'][name]
    return d/name

def h(s):
    return int(hashlib.sha256(('eq1218|'+str(s)).encode()).hexdigest(),16)

def inputs():
    d={}
    for k in ('inventory01','replica01'):
        for f in ('events','samples','labels'):
            d.setdefault(f,[]).extend(rows(prior(k,f+'.jsonl')))
    items=rows(prior('replica01','items.jsonl'))
    people=d['samples']
    ev=d['events']
    labels=d['labels']
    assert len(people)==700 and len(ev)==199*len(people)==len(labels)
    assert all(p['u']==1+i for i,p in enumerate(people))
    assert all(e['u']==i//199+1 and i==e['i']==l['i'] and l['y'] in (0,1)
               for i,(e,l) in enumerate(zip(ev,labels,strict=True)))
    return people,ev,[e['y'] for e in labels],{z['q']:z for z in items}
