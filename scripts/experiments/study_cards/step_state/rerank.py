"""Can a second information channel limit retrieval-induced spurious links?"""
from .retrieval import choices,score_choice,rank_keys,paired,h
from .io import read,use,write,sha,lines,rows
from .stream import full_data
from . import DIR,ROOT

def verify_choice(pair,q,methods,assigned,y):
    return (len({y[e['i']] for e in pair})==2 and
        all(assigned[q][m]==assigned[e['q']][m] for e in pair for m in methods))

def select(pairs,q,voters,assigned,y):
    return next((p for p in pairs if verify_choice(p,q,voters,assigned,y)),pairs[0])

def run(out,mode,retrieval,prior=None):
    spec=read(use(retrieval,'checks.json'))
    bank={x['q']:x for x in rows(use(spec['source'],'math.jsonl'))}
    mapping=read(use(spec['method'],'mapping.json'))
    cases=[e for e in rows(use(spec['source'],'samples.jsonl')) if e['u']>420]
    base={e['i']:e for e in rows(use(retrieval,'samples.jsonl'))}
    ev,y,people,it,_=full_data(True)
    cfg=dict(source=sha(use(retrieval,'samples.jsonl')),code=sha(DIR/'rerank.py'),plan=sha(ROOT/'检索误引补查.md'),api=0)
    write(out/'settings.json',cfg)
    if mode=='smoke':cases=cases[:15]
    else:assert mode=='full' and cfg==read(use(prior,'settings.json')) and len(cases)==208
    voters=['rule','tags','text','rule.tags','rule.text','tags.text','rule.tags.text']
    comparisons=[];inputs=[]
    for e in cases:
        q=e['q'];i=e['i'];u=e['u']
        g,pairs=choices(q,ev[(u-1)*199:u*199],bank,it,e['t'])
        index=base[i]
        assert [v['i'] for v in g]==index['pool']
        choices0={'original':pairs[0],'variety':max(pairs,key=lambda z:rank_keys('variety',z,q,mapping,y,it))}
        for k in voters:choices0[k]=select(pairs,q,k.split('.'),mapping,y)
        results={};decisions={}
        rev=h('order'+str(i))%2
        for k in ('rule','tags','text'):
            op=dict(choices0,free=max(pairs,key=lambda z:rank_keys(k+'.two',z,q,mapping,y,it)))
            for strategy,pair in op.items():
                if strategy in voters and k not in strategy.split('.'):continue
                info,s=score_choice(k,q,pair,mapping,y,rev)
                if strategy in ('free','original'):
                    ref=k+'.'+('two' if strategy=='free' else 'original')
                    assert index['scores'][ref]==s
                modekey=k+'.by.'+strategy
                results[modekey]=dict(s,replaced=int(info['ids']!=e['old']))
                decisions[modekey]=info
                if strategy!='original' and len(inputs)==0:
                    comparisons.append((modekey,k+'.by.original'))
                    if strategy in voters:
                        comparisons.extend([(modekey,k+'.by.'+w) for w in ['variety','free']])
        inputs.append(dict(q=q,i=i,u=u,part=e['part'],qs=e['qs'],cluster=e['cluster'],scores=results,choices=decisions))
    lines(out/'samples.jsonl',inputs)
    if mode=='smoke':print('checked',len(inputs));return
    clusters={k:v['cluster'] for k,v in bank.items()}
    for name in ['all','stage','dev']:
        z=[e for e in inputs if e['part']==name or name=='all']
        counts={k:{m:sum(e['scores'][k][m] for e in z) for m in v} for k,v in z[0]['scores'].items()}
        reports={}
        for metric in ['used','both','right','wrong','win','loss','none']:
            reports[metric]=paired(z,comparisons,clusters,metric)
            for a,b in comparisons:
                gap=[];touched=[]
                for e in z:
                    touched.append({clusters[q] for q in e['qs']+e['choices'][a]['qs']+e['choices'][b]['qs']})
                    gap.append(e['scores'][a][metric]-e['scores'][b][metric])
                vals=[]
                for c in set.union(*touched):
                    rest=[g for g,v in zip(gap,touched) if c not in v]
                    if rest:vals.append(sum(rest)/len(rest))
                row=reports[metric][a+'-'+b]
                row['leave_original']=row.pop('leave_any')
                row['leave_any']=[min(vals),max(vals)]
        write(out/(name+'.json'),dict(n=len(z),counts=counts,comparisons=reports))
        print(name,len(z),{k:(v['replaced'],v['used'],v['wrong'],v['right']) for k,v in counts.items() if k.startswith('rule.')})
    write(out/'checks.json',dict(n=len(inputs),seed=1218,reps=5000,api=0,code=cfg))
