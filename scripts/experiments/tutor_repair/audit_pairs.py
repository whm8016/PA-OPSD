"""Rebuild eligibility, source of the selected labels and personalisation controls."""
from .task import *
from collections import Counter
import random,sys

def run(o,out):
    out.mkdir()
    p=o/'panel02';d=o/'fit01/result'
    assert read(o/'fit01/verified.json')['ok']
    check=read(p/'manifest.json')
    for x,h in check['sources'].items():assert digest(x)==h
    meta=read(p/'meta.json')
    seen=set()
    for k,segment in check['blocks'].items():
        ids={meta[v]['qid'] for v in segment}
        assert not ids & seen
        seen.update(ids)
    v=set()
    m={}
    for k in [1,2,3]:
        source=rows(p/f'learn{k}.jsonl')
        gate=rows(p/f'check{k}.jsonl')
        for pair in source+gate:
            a,t=pair
            assert change(a,split(t)[1][H])==t and facts(a)==facts(t)
            assert sorted(map(date,split(t)[1][H]))==list(map(date,split(t)[1][H]))
        alltargets={}
        for arm in ['live','fixed','random','rule']:
            tag=arm+str(k)
            key=('live' if arm=='live' and k>1 else 'fixed')+str(k)
            z=rows(d/f'{key}_source.jsonl')
            pool=read(d/f'{tag}_pool.json')
            selected=pool[:24]
            actual=read(d/(('live1' if tag=='fixed1' else tag)+'_examples.json'))
            stats=Counter()
            chosen=[]
            entries={}
            for j,pair in enumerate(source):
                u,w=z[2*j:2*j+2]
                rs=[u['content'],w['content']]
                assert all(x['id']==r['id'] and all(x[b]==val for b,val in status(r,x['content']).items()) for x,r in zip([u,w],pair))
                valid=rank(pair,rs)
                if not valid:stats['no_positive']+=1
                elif not u['first'] or not w['first']:stats['missing_first']+=1
                else:
                    entries[j]=valid
                    chosen.append(j)
                    stats['available_'+str(valid['priority'])]+=1
                if arm=='live':
                    add(out/'activity.jsonl',dict(round=k,j=j,q=facts(pair[0])[0],target=valid,views=rs,record=split(pair[0])[1][H],
                        selected=j in {e['idx'] for e in selected}))
            random.Random(1216+k).shuffle(chosen)
            if arm!='random':chosen.sort(key=lambda j:-entries[j]['priority'])
            assert chosen==[x['idx'] for x in pool]
            targets={}
            for n,a in enumerate(selected):
                idx=a['idx']
                x,y=actual[2*n:2*n+2]
                g=facts(source[idx][0])[1]
                expected=next(q(m) for m in split(source[idx][0])[1][H] if q(m) in g) if arm=='rule' else entries[idx]['target']
                assert x['id']==y['id']==source[idx][0]['id']==a['id'] and x['label']==y['label']==expected and expected in g
                assert arm=='rule' or expected in a['answers']
                targets[idx]=expected
                stats['selected_'+str(a['priority'])]+=1
                stats['changed_references']+=sum(t!=expected for t in a['answers'])
                stats['changed_invalid']+=sum(t!=expected and t not in g for t in a['answers'])
                if arm=='live':v.add(expected)
            stats['n']=len(chosen)
            alltargets[arm]=targets
            m[tag]=dict(stats)
        for arm in ['live','random','rule']:
            common=alltargets[arm].keys()&alltargets['fixed'].keys()
            m[arm+str(k)]['shared_fixed']=len(common)
            m[arm+str(k)]['diff_label']=sum(alltargets[arm][i]!=alltargets['fixed'][i] for i in common)
    write(out/'allocation.json',m)
    write(out/'labels.json',sorted(v))
    print('actual target IDs',len(v))
    for name,s in m.items():print(name,s['n'],s.get('selected_2',0),s['changed_references'],s.get('shared_fixed'),s.get('diff_label'))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
