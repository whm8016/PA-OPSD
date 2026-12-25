"""Recover only the new labels after a second reading of a previously evaluated arm."""
from pathlib import Path
import sys,math
import numpy as np
from . import R,read,rows,lines,dump,sha
from . import readout
from .compare import flags,contrast


def restore(orig,source,single):
    readout.finish(source)
    readout.finish(orig)
    cfg=read(source/'binding.json')
    blind=read(single/'binding.json')
    assert set(cfg['files'])=={'math','clean'} and list(blind['files'])==['math']
    assert cfg['files']['math']==blind['files']['math']
    assert cfg['files']['clean']==read(orig/'binding.json')['files']['clean']
    mixed=readout.masked(source);only=readout.masked(single)
    by=rows(source/'math.jsonl')
    out=[]
    for k,(x,v,m) in enumerate(zip(mixed,only,by,strict=True),1):
        j=m['masked_index'];assert j in (0,1)
        assert v==dict(x,answers=[x['answers'][j]]) and m['id']==x['id'] and m['i']==x['i']==k
        out.append(str(k)+'\t'+m['code']+'\t'+'本条为原盲读'+('a','b')[j]+'。'+m['note'])
    assert len(out)==140 and not any('\n' in v for v in out)
    parts=single/'part001.tsv'
    text='\n'.join(out)+'\n'
    if not parts.exists():parts.write_text(text,encoding='utf8')
    assert parts.read_text('utf8')==text
    readout.finish(single)
    for a,b in zip(by,rows(single/'math.jsonl'),strict=True):
        assert all(a[k]==b[k] for k in ['code','id','i','q']) and b['note'].endswith(a['note'])


def stats(orig,source):
    a,b,m=rows(orig/'clean.jsonl'),rows(source/'clean.jsonl'),rows(source/'math.jsonl')
    cases=[]
    for x,y,t,d in zip(a,b,m,readout.masked(source),strict=True):
        assert x['id']==y['id']==t['id']==d['id'] and x['q']==y['q']==t['q']==d['qid']
        cases.append(dict(i=x['i'],q=x['q'],image=d['image'],original=x['code'],repeated=y['code'],
                          treatment=t['code'],original_note=x['note'],second_note=y['note']))
    assert len(cases)==140
    table={}
    for key in ['H','O','K','B','L','wrong_facts','supported','M','U','D','step','safe_step']:
        data=cases if key not in ('M','U','D','step','safe_step') else [x for x in cases if not x['image']]
        qs=[x['q'] for x in data]
        first,second,matharm=(np.array([int(flags(x[m])[key]) for x in data],int)
                              for m in ('original','repeated','treatment'))
        table[key]=dict(n=len(data),old=int(first.sum()),new=int(second.sum()),agreed=int(sum(first==second)),
                   removed=[x['i'] for x,r,s in zip(data,first,second) if r>s],
                   added=[x['i'] for x,r,s in zip(data,first,second) if r<s],
                   math=int(matharm.sum()),previous=contrast(matharm,first,qs),sameread=contrast(matharm,second,qs))
    return cases,table


def run(tag):
    assert tag.isalnum()
    orig=R/'blind02';source=R/'rereview03';single=R/'blind03'
    restore(orig,source,single)
    x,tab=stats(orig,source)
    out=R/tag
    out.mkdir()
    lines(out/'label_pairs.jsonl',x)
    proof=dict(program=sha(Path(__file__)),n=140,reader='Codex, same reader twice',api=0,
        plan=sha(R/'数学组盲读补充.md'),labels=sha(out/'label_pairs.jsonl'),
        sources={p.name:sha(p/'result.json') for p in [orig,source,single]},counts=tab)
    dump(out/'verified.json',proof)
    for k,v in tab.items():print(k,*(v[what] for what in ['n','old','new','agreed','math']))


if __name__=='__main__':run(*sys.argv[1:])
