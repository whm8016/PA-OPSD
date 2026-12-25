"""Did the cached, checked claim recur on today's on-policy drafts? Training data only."""
from . import *
from .plan import DATA,AUD
from .execute import attest
from ..grounded42.readout import normalize
import random,sys,re
from collections import Counter,defaultdict
POLICY=R/'旧稿与当稿核对约定.md'
ARMS=('b2','b4','b5','b6')

def pack(tag,*names):
    sources={}
    for name in names:
        job=R/name;proof=attest(job);k=proof['arm']
        assert k in ARMS and k not in sources and proof['fit']==128 and proof['steps']==32
        sources[k]=rows(job/'result/rollouts.jsonl')
    assert set(sources)==set(ARMS)
    d=R/tag;d.mkdir();rng=random.Random(261221);table=[];mapping={}
    for a,t in zip(rows(AUD/'audit.jsonl'),rows(DATA/'fit.jsonl'),strict=True):
        i=a['i'];assert a['id']==t['id']
        answers=[];index={}
        for k in rng.sample(ARMS,4):
            x=sources[k][i]
            assert x['id']==a['id'] and x['extra']==(k in ('b5','b6') and bool(a['correction']))
            assert x['prompt']==prompt(t['public'])
            if x['response'] not in answers:answers.append(x['response'])
            index[k]=dict(j=answers.index(x['response']),truncated=x['tokens'][-1] not in [151643,151645])
        if not a['correction']:continue
        mapping[str(i)]=index
        table.append(dict(i=i,kind=t['kind'],q=t['q'],card=card(t)['可引用历史'],problem=header(t),answers=answers,
            wrong=a['correction']['negative'],fact=a['correction']['fact'],note=a['first_review']))
    assert len(table)==len(mapping)==29
    lines(d/'masked.jsonl',table);dump(d/'map.json',mapping)
    dump(d/'binding.json',dict(policy=sha(POLICY),source=sha(__file__),files={p.name:sha(p) for p in d.iterdir()},
        groups={n:sha(R/n/'verified.json') for n in names},eligible=29,all=128,unique=sum(len(x['answers']) for x in table),api=0))

def load(tag):
    d=R/tag;c=read(d/'binding.json')
    assert c['policy']==sha(POLICY)
    assert all(sha(d/k)==v for k,v in c['files'].items()) and all(sha(R/k/'verified.json')==v for k,v in c['groups'].items())
    return d,rows(d/'masked.jsonl')

def show(tag,a,b):
    d,xs=load(tag)
    for x in xs[int(a)-1:int(b)]:
        print(x['i'],x['kind'],normalize(x['problem'].split('知识点:')[0]))
        print(x['note'],x['fact'],normalize(x['wrong'])[:95])
        for t in x['card']:print(t.splitlines()[0],t[-1],normalize(t.split('知识点:')[0])[:72])
        for j,v in enumerate(x['answers']):print(chr(97+j),normalize(v))

def finish(tag):
    d,items=load(tag);marks={}
    for f in sorted(d.glob('part*.tsv')):
        for s in f.read_text('utf8').splitlines():
            i,m,text=s.split('\t');i=int(i)
            assert i not in marks and set(m)<=set('SRNU') and text.strip()
            marks[i]=(m,text)
    assert set(marks)=={x['i'] for x in items}
    out=[];mapping=read(d/'map.json')
    for x in items:
        i=x['i'];m,note=marks[i];assert len(m)==len(x['answers'])
        for arm,v in mapping[str(i)].items():
            out.append(dict(i=i,q=x['q'],kind=x['kind'],arm=arm,mark=m[v['j']],note=note,**v))
    assert len(out)==116
    stats={}
    for k in ARMS:
        xs=[x for x in out if x['arm']==k]
        stats[k]=dict(total=128,uncovered=99,eligible=29,truncated=sum(x['truncated'] for x in xs),
            all=dict(Counter(x['mark'] for x in xs)),by_kind={kind:dict(Counter(x['mark'] for x in xs if x['kind']==kind)) for kind in 'HME'})
    lines(d/'verdicts.jsonl',out)
    dump(d/'verified.json',dict(binding=sha(d/'binding.json'),marks={p.name:sha(p) for p in d.glob('part*.tsv')},
        stats=stats,records=sha(d/'verdicts.jsonl'),api=0,viewer='Codex, after prediction'))
    print(stats)
if __name__=='__main__':{'pack':pack,'show':show,'finish':finish}[sys.argv[1]](*sys.argv[2:])
