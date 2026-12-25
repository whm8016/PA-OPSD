"""Compile hand-checked demonstrations and matched public/teacher messages at the source."""
from .common import *
from .opening import ASK
import csv
def demos():
    f=DATA/'demonstrations.psv'
    src=list(csv.DictReader(f.read_text('utf8').splitlines(),delimiter='|'))
    d={int(r['idx']):r for r in src}
    assert len(d)==len(src)==32
    for k,r in d.items():
        assert r['step'].endswith('。') and r['ask'].endswith('？') and all(0<len(t)<96 for t in r.values())
        text=r['step']+r['ask']
        assert text.count('？')==1 and not set('[]')&set(text) and not any(s in text for s in ['备课','做对','你以前','掌握','诊断'])
        # The seam is checked on the actual joint string. No token offset inferred solely from character length.
        x=encode(text)
        assert decode(x)==text and not set(x)&{151643,151644,151645}
        cut=next(j for j in range(1,len(x)) if decode(x[:j]).startswith(r['step']))
        assert decode(x[:cut])==r['step'] and decode(x[cut:])==r['ask']
        r.update(target=x+[151645],example=text,cut=cut)
    return d
def run(out,panel):
    pin=read(use(panel,'info.json'))
    assert pin['scope']=='opening'
    info=read(use(pin['roles'],'info.json'))
    src={x['idx']:x for x in rows(use(info['bank'],'observations.jsonl'))}
    gold=demos()
    assert sorted(gold)==info['fit'] and not set(gold)&set(info['validation'])
    work=[]
    for row in rows(use(panel,'tasks.jsonl')):
        j=row['idx'];a=src[j];d=gold[j]
        assert not row['prefix'] and row['q']==a['q'] and row['u']==a['u']
        orig=row['prompts']['P'];teacher=row['prompts']['M']
        assert orig['messages'][1]['content']==a['public'][1]['content']+'\n'+ASK
        assert d['example'] not in str(orig) and d['example'] not in str(teacher)
        assert teacher['messages'][1]['content'].startswith(orig['messages'][1]['content']+'\n')
        assert a['annotation']['note'] in teacher['messages'][1]['content']
        assert len(teacher['ids'])+224<=4096
        z=orig['messages'][1]['content'].split('\n预测诊断：')[-1].splitlines()[0]
        work.append(dict(idx=j,u=a['u'],q=a['q'],id=a['id'],public=orig,teacher=teacher,
           prediction=z,example=d['example'],target=d['target'],cut=d['cut']))
    assert len(work)==len(gold)==len(set(t['u'] for t in work))
    lines(out/'tasks.jsonl',work)
    lines(out/'samples.jsonl',[dict(idx=z['idx'],q=z['q'],u=z['u'],prediction=z['prediction'],
                     n=len(z['public']['ids']),m=len(z['teacher']['ids']),step=z['cut'],
                     ask=len(z['target'])-z['cut']-1,eos=1) for z in work])
    (out/'demo.psv').write_bytes((DATA/'demonstrations.psv').read_bytes())
    meta=dict(panel=panel,demo=sha(out/'demo.psv'),n=len(work),roles=pin['roles'],total_ce=sum(len(x['target']) for x in work),
              step_positions=sum(x['cut'] for x in work),max_ce=max(len(x['target']) for x in work),
              max_prompt=max(len(x['teacher']['ids']) for x in work),api=0,updates=0)
    write(out/'info.json',meta);print(meta)
