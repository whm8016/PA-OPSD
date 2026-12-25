"""Double-check turn-level marks, restore arm labels, paired bootstrap and guardrails."""
from . import *
from .readout import *
from .stats import paired
from collections import Counter,defaultdict
import statistics,math,numpy as np
TYPES={'r':'关系','a':'计算','c':'条件','t':'操作','f':'结果'}
TEXT=['M','step','D','P','U','W','coverage','safe_step','strict_step','cautious_step_link']
ALL=['wrong_facts','grounded','B','H','O','K','L','assertion','cites','outside','missing','ties','empty','cap','past192']
def mark(x):
    kind=None
    if x.startswith('M'):
        assert len(x)>=2 and x[1] in TYPES,x
        kind=TYPES[x[1]];x=x[0]+x[2:]
    return x,kind

def parse(home,items,complete):
    outputs={}
    for f in sorted(home.glob('part*.tsv')):
        for line in f.read_text('utf8').splitlines():
            if not line.strip():continue
            a=line.split('\t')
            assert len(a)==3,(f.name,line)
            i=int(a[0]);codes=a[1].split();note=a[2].strip()
            assert 1<=i<=140 and i not in outputs and note,(i,note)
            item=items[i-1];assert i==item['i'] and len(codes)==len(item['answers']),(i,len(item['answers']),codes)
            for j,v in enumerate(codes):
                code,typ=mark(v)
                legal(code,item['image'])
                assert set(code[1:])<=set('DHOKBL'),(i,code)
                if typ:
                    letter=chr(j+97)
                    quote=re.search(letter+'「([^」]+)」',note)
                    assert quote,(i,letter,'need quoted phrase')
                    take=normalize(quote[1])
                    compact=lambda s:re.sub(r'\s+','',normalize(s))
                    assert take and compact(take) in compact(item['answers'][j]),(i,letter,take)
            outputs[i]=(codes,note)
    if complete:assert set(outputs)==set(range(1,141)),sorted(set(range(1,141))-set(outputs))
    return outputs

def verify_marks(tag):
    d,ms=material(tag);v=parse(d,ms,False)
    print('checked',len(v),sum(len(a[0]) for a in v.values()),'next',sorted(set(range(1,141))-set(v))[:3])

def counts(group):
    text=[x for x in group if not x['image']]
    assert len(text)>0
    t={k:sum(x['local'][k] for x in (text if k in TEXT else group)) for k in TEXT+ALL}
    assert sum(t[k] for k in 'PMUW')==len(text) and t['coverage']==t['P']+t['M']
    t['math_type']=dict(Counter(x['kind'] for x in text if x['kind']))
    t['conditional_error']=t['M']/t['coverage'] if t['coverage'] else None
    t['n']=len(group);t['text']=len(text);t['image']=len(group)-len(text)
    t['items']=len({x['q'] for x in group});t['text_items']=len({x['q'] for x in text})
    t['length']=statistics.mean(x['tokens'] for x in group)
    return t

def effects(l,r):
    assert all(a['id']==b['id'] and a['q']==b['q'] and a['image']==b['image'] for a,b in zip(l,r,strict=True))
    res={}
    for k in ['M','step','D','coverage','wrong_facts','grounded','B','cites','missing','strict_step']:
        pairs=[(a,b) for a,b in zip(l,r) if k not in TEXT or not a['image']]
        a,b=zip(*pairs)
        res[k]=paired([x['q'] for x in a],[x['local'][k] for x in a],[x['local'][k] for x in b])
    return res

def finish(tag,dest):
    d,items=material(tag);vs=parse(d,items,True)
    assert len(vs)==140
    lock={p.name:sha(p) for p in d.glob('part*.tsv')}
    if not (d/'marks.json').exists():dump(d/'marks.json',lock)
    assert read(d/'marks.json')==lock
    dest=R/dest;dest.mkdir()
    mapping=read(d/'key.json');details=rows(d/'details.jsonl')
    strict=rows(R/'audit02/dev_overlap.jsonl')
    by=defaultdict(list);records=[]
    for row in details:
        i=row['i'];arm=row['arm'];v,w=vs[i];pos=mapping[str(i)][arm]
        mc=v[pos];code,kind=mark(mc)
        x=items[i-1]
        assert i==strict[i-1]['i']==len(by[arm])+1 and row['id']==strict[i-1]['id'] and row['q']==x['q']
        local=record(code,row)
        local.update(coverage=int(code[0] in 'MP'),past192=int(row['past192']))
        note=w;quote=None
        if kind:quote=re.search(chr(97+pos)+'「([^」]+)」',note)[1]
        r=dict(**row,strict=strict[i-1]['strict'],code=code,kind=kind,quote=quote,note=note,index=pos,
            response=x['answers'][pos],local=local)
        by[arm].append(r);records.append(r)
    assert len(by)==8 and all(len(x)==140 for x in by.values())
    lines(dest/'verdicts.jsonl',records)
    stats={}
    comparisons=verify()['paired']+['b6-b5','b1-b0','b2-b0','b3-b0','b4-b0','b5-b0','b6-b1']
    for key in ['all','strict']:
        subsets={a:[x for x in ls if key=='all' or x['strict']] for a,ls in by.items()}
        tallies={k:counts(v) for k,v in subsets.items()}
        assert all(v['n']==(140 if key=='all' else 72) and v['text']==(86 if key=='all' else 47) for v in tallies.values())
        pairs={k:effects(*[subsets[q] for q in k.split('-')]) for k in comparisons}
        interaction={}
        for k in ['M','step','wrong_facts','grounded','cites']:
            ex={g:[x for x in subsets[g] if k not in TEXT or not x['image']] for g in ('b6','b4','b5','b2')}
            interaction[k]=paired([x['q'] for x in ex['b6']],*[[u['local'][k]-v['local'][k] for u,v in zip(ex[a],ex[b],strict=True)] for a,b in [('b6','b4'),('b5','b2')]])
        stats[key]=dict(tally=tallies,pairs=pairs,interaction=interaction)
    dump(dest/'summary.json',stats)
    dump(dest/'verified.json',dict(n=len(records),valid=140,blinded=sha(d/'binding.json'),marks=sha(d/'marks.json'),
       source=sha(__file__),verdicts=sha(dest/'verdicts.jsonl'),summary=sha(dest/'summary.json'),api=0,
       reviewer='Codex, exploratory, no independent human annotation'))
    print({k:[v[t] for t in ['M','step','D','wrong_facts','grounded','cites']] for k,v in stats['all']['tally'].items()})
if __name__=='__main__':
    {'check':verify_marks,'finish':finish}[sys.argv[1]](*sys.argv[2:])
