"""Separate changing the prompt, the evidence, the route and the teaching style. No model output is repaired."""
from .common import *
from .score import paired
from collections import defaultdict
def run(out,stage,bridge):
    info=read(use(stage,'info.json'));body=rows(use(stage,'samples.jsonl'))
    data={};views=defaultdict(set);raw={}
    b=read(use(bridge,'verified.json'));assert b['api']==b['steps']==0
    state={r['idx']:r for r in rows(use(bridge,'samples.jsonl'))}
    ref=read(use(info['readout'],'info.json'))['deploy']
    assert ref=='deploy01'
    source={y['idx']:y for y in rows(use(ref,'samples.jsonl'))}
    for x in body:
        i=x['idx'];key=x['model'];f=x['field']
        assert (key,f,i) not in data
        v=source[i];s=state[i]
        assert v['q']==s['q']==x['q'] and x['u']==s['u']
        if f in 'JDT':
            old=dict(J='own',D='other',T='total')[f]
            assert x['route']==v['routes'][f]=={'ask':'A','hint':'B'}[s[old]]
        data[key,f,i]=x;views[key].add(f)
        assert raw.setdefault((i,key,x['input_hash']),x['contents'])==x['contents']
    metrics=('finished','error','answer','uncertain','empty','capped')
    obs=[];report={}
    for model,ids in views.items():
        for pair in ('IR','FI','HF','JH','JT','JD','AB'):
            a,c=pair
            if not set(pair)<=ids:continue
            opts=[]
            for i in range(140):
                x=data[model,a,i];y=data[model,c,i];z=state[i]
                sw=x['input_hash']!=y['input_hash']
                if pair in ('JT','JD'):
                    assert sw==(x['route']!=y['route'])
                    if pair=='JT':assert sw==z['changed']
                if not sw:assert x['contents']==y['contents']
                if pair!='HF':assert x['prediction']==y['prediction']
                can=bool(x['tag'] and y['tag'])
                grade={k:int(x[k])-int(y[k]) for k in metrics} if can else None
                vis='no_record' if z['n']==0 else 'absent' if not z['visible'] else 'all' if z['all_visible'] else 'partial'
                opts.append(dict(model=model,pair=pair,idx=i,q=x['q'],cluster=x['cluster'],changed_input=sw,visible=vis,
                    old=y['route'],new=x['route'],image=x['image'],changed_diagnosis=x['prediction']!=y['prediction'],
                    changed_reply=x['contents']!=y['contents'],checked=can,changes=grade,history=z['n'],shown=z['visible']))
            obs+=opts
            if pair in ('JT','JD'):assert sum(t['changed_input'] for t in opts)==(21 if pair=='JT' else 28)
            table={}
            for name,select in {'all':lambda v:True,'changed':lambda v:v['changed_input'],
                'changed_full':lambda v:v['changed_input'] and v['visible']=='all',
                'changed_partial_or_absent':lambda v:v['changed_input'] and v['visible'] in ('partial','absent'),
                'changed_to_ask':lambda v:v['changed_input'] and v['new']=='A',
                'changed_to_hint':lambda v:v['changed_input'] and v['new']=='B'}.items():
                rows0=[x for x in opts if select(x)]
                if not rows0:continue
                n=len(rows0);tested=[x for x in rows0 if x['checked']]
                summary=dict(n=n,math_known=len(tested),image=sum(t['image'] for t in rows0),
                      **{k:sum(t[k] for t in rows0) for k in ('changed_input','changed_reply','changed_diagnosis')})
                # No inference on a partial set of known math labels.
                if len(tested)==n-summary['image'] and tested:
                    vec=[dict(idx=t['idx'],q=t['q'],cluster=t['cluster'],**t['changes']) for t in tested]
                    summary.update(increase={m:sum(t[m]>0 for t in vec) for m in metrics},
                        decrease={m:sum(t[m]<0 for t in vec) for m in metrics},paired=paired(vec,metrics))
                table[name]=summary
            report[model+'@'+pair]=table
            print(model,pair,[(k,t['n'],t['changed_reply'],t['math_known']) for k,t in table.items() if k in ('all','changed')])
    lines(out/'samples.jsonl',obs);write(out/'report.json',report)
    write(out/'info.json',dict(stage=stage,bridge=bridge,api=0,steps=0,n=len(obs)))
