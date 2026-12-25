"""Trace bracketed question numbers, retaining original IDs only inside local audit artifacts."""
from collections import Counter
import sys,math
from . import *
from .numbers import DIGITS,fields,taken
from .plan import verify,DATA,SPECS
from .tables import names,save,tab,row
from ..dk_joint42.state import raw
from ..study_cards.classifier_content import fields as info,unpack
from ..reliable128 import digest
from ..reliable128.lineage import load_original,norm
from .quality import SECOND

RULE=R/'父代文字核对约定.md'
ARMS=('b2','b4','b5','b6')
def records(raw_row,current):
    c,h=unpack(raw_row);w=info(c)
    assert w['qid']==current and len(h)==199
    hs=[info(t) for t in h]
    prior={z['qid'] for z in hs if z['date']<w['date']}
    tied={z['qid'] for z in hs if z['date']==w['date']}-prior
    assert not any(v['date']>w['date'] for v in hs)
    return prior,tied
def assign(item,text,earlier,simultaneous):
    r=fields(item,text)
    out=set(r['outside'])
    p,t=out&earlier,out&simultaneous
    assert not p&t and set(r['in_card'])<=earlier
    return {**r,'earlier':sorted(p),'same_time':sorted(t),'absent':sorted(out-earlier-simultaneous)}
def comparison(a,b):
    # Require the same out-of-card identifier in the same person's explicitly matched logs.
    out=set(a['outside'])&set(b['outside'])
    return dict(old=sorted(set(a['old'])&set(b['old'])),outside=sorted(out),
         recovered=sorted(out&set(a['earlier'])),absent=sorted(out&set(a['absent'])))
def combine(values):
    return dict(n=len(values),**{k:sum(bool(v[k]) for v in values) for k in
        ('old','in_card','outside','current','earlier','same_time','absent')})
def direct(parent,log,step,pos,tok):
    y=parent['content']
    assert log['id']==parent['id'] and log['prompt']==prompt(parent['public'])
    assert log['tokens']==encode(y)+[EOS] and tok.decode(log['tokens'],skip_special_tokens=True)==y
    have=(pos-1)%4==0
    gradients=step['direct_grad'] if have else [0]*len(log['tokens'])
    n=taken(log['tokens'],gradients,y,tok)
    if not have:
        for u in n:u['norm']=None
    else:assert all(math.isfinite(v) and v>0 for u in n for v in u['norm'])
    return n
def run(tag):
    plan=verify();out=R/tag;out.mkdir()
    prior=SECOND/'lineage01';doc=read(prior/'manifest.json')
    old,steps,meta=load_original(MATCH.parents[1]/'sft420','sft420','plan_a/train.py')
    assert meta==doc['info']['first'] and meta['adapter']==BASE==read(R/'weights_full01/verified.json')['parent']
    assert sha(prior/'people.jsonl')==doc['people.jsonl'] and sha(MATCH/'sft420.jsonl')==doc['info']['dataset']
    first={x['id']:x for x in rows(MATCH/'sft420.jsonl')}
    q=read(R/'numbers02/verified.json')
    assert sha(R/'numbers02/training.jsonl')==q['training'] and sha(R/'numbers02/deployment.jsonl')==q['deployment']
    n={(a['arm'],a['i']):a for a in rows(R/'numbers02/training.jsonl')}
    bd=read(R/'boundary01/verified.json')
    t=raw/'sft_legacy.jsonl'
    assert sha(t)==bd['actual']['fit']['archive'] and sha(DATA/'fit.jsonl')==bd['actual']['fit']['actual']
    origin={x['sample_id']:x for x in rows(t)}
    fit=rows(DATA/'fit.jsonl')
    assert [v['id'] for v in fit]==plan['fit']
    runs={}
    for k in [z for z in SPECS if z not in ['raw','b0']]:
        d=R/(k+'_full01');fn=d/'result/rollouts.jsonl'
        assert sha(d/'verified.json')==q['inputs'][d.name] and sha(fn)==read(d/'verified.json')['artifacts']['rollouts.jsonl']
        runs[k]=rows(fn)
    details=[];allphrases=[];tok=engine()
    for i,(x,v) in enumerate(zip(fit,rows(prior/'people.jsonl'),strict=True),1):
        a=first[x['id']];p=v['row'];log=old[p-1]
        assert v['i']==i and v['q']==qid(x)==qid(a) and log['id']==x['id']
        assert (a['public']==x['public'])==v['public_equal']
        assert digest(a['content'])==v['original_target']
        e,tied=records(origin[x['id']],v['q'])
        positions=direct(a,log,steps[(p-1)//4],p,tok)
        assert ((p-1)%4==0)==v['direct_first']
        obs=assign(a,a['content'],e,tied)
        result=dict(i=i,q=v['q'],parent_order=p,same_prompt=v['public_equal'],observed=v['direct_first'],
              parent=obs,references=positions,public_numbers=sorted({r.splitlines()[0].strip('[]') for r in card(x)['可引用历史']}),
              old_text=a['content'],matched={},online={})
        direct_text={}
        for k,z in runs.items():
            item=z[i-1]
            assert item['id']==x['id'] and item['prompt']==prompt(x['public'])
            rec=n[k,i];mask=item['keep'];offset=mask.count(0)
            assert all(vv==int(j>=offset) for j,vv in enumerate(mask))
            y=tok.decode(item['gold'][offset:],skip_special_tokens=True)
            pre=tok.decode(item['gold'][:offset],skip_special_tokens=True)
            assert not DIGITS.search(y) and not any(item['ce_gradient'][:offset])
            assert fields(x,pre)==rec['prefix']
            mode='full' if SPECS[k][0]=='full' else 'first'
            assert direct_text.setdefault(mode,y)==y
            if mode=='first':assert direct_text.setdefault('prefix',pre)==pre
            if k in ARMS:
                w=item['response'];online=assign(x,w,e,tied)
                assert all(online[f]==h for f,h in rec['online'].items())
                assert [r['digits'] for r in rec['positions']]==DIGITS.findall(w)
                for r in rec['positions']:
                    assert r['norm']==[item['kl_gradient'][j] for j in r['position']]
                direct_text[k]=w
                result['online'][k]=online;result['matched'][k]=comparison(obs,online)
        assert x['teacher'][-1]['content'].startswith(x['public'][-1]['content'])
        direct_text['preparation']=x['teacher'][-1]['content'][len(x['public'][-1]['content']):]
        direct_text['feedback']=x['extra'] or ''
        result['prefix']=fields(x,direct_text['prefix'])
        result['preparation']=fields(x,direct_text['preparation'])
        result['feedback']=fields(x,direct_text['feedback'])
        details.append(result)
        for t0 in v['T0']:
            if not t0['line_in_ce'] or t0['tag'] not in ['P','S','M']:continue
            s=norm(t0['line']);assert s and s in norm(a['content'])
            allphrases.append(dict(i=i,q=v['q'],original=t0['line'],code=t0['tag'],
                 repeated={k:s in norm(y) for k,y in direct_text.items()}))
    assert len(details)==128 and [x['i'] for x in details if not x['same_prompt']]==[43]
    stats=dict(parent=combine([r['parent'] for r in details]),covered=sum(z['observed'] for z in details),
       public_same=sum(z['same_prompt'] for z in details),supervised=sum(len(r['position']) for z in details for r in z['references']),
       measured=sum(len(r['position']) for z in details for r in z['references'] if r['norm'] is not None),
       prefix=sum(bool(z['prefix']['brackets']) for z in details),prep=sum(bool(z['preparation']['brackets']) for z in details),
       feedback=sum(bool(z['feedback']['brackets']) for z in details),online={},match={},phrases={})
    for k in ARMS:
        stats['online'][k]=combine([r['online'][k] for r in details])
        assert stats['online'][k]['old']==q['summary'][k]['rollout_old']
        stats['match'][k]={label:[z['i'] for z in details if z['matched'][k][label]]
                          for label in ('old','outside','recovered','absent')}
    for c in ['P','S','M']:
        a=[v for v in allphrases if v['code']==c]
        stats['phrases'][c]=dict(n=len(a),people=len({r['i'] for r in a}),
          **{k:sum(r['repeated'][k] for r in a) for k in a[0]['repeated']})
    assert stats['covered']==33 and len(details)==stats['parent']['n']
    lines(out/'details.jsonl',details);lines(out/'phrase.jsonl',allphrases)
    dump(out/'summary.json',stats)
    dump(out/'verified.json',dict(people=128,dev=140,program=sha(__file__),rule=sha(RULE),api=0,
          source=meta,plan=sha(R/'plan.json'),raw=bd['actual']['fit']['archive'],runs=sha(R/'numbers02/verified.json'),
          reference=sha(prior/'manifest.json'),files={f.name:sha(f) for f in out.iterdir()}))
    print(stats['parent'],stats['supervised'],stats['measured'],stats['phrases'])
if __name__=='__main__':run(*sys.argv[1:])
