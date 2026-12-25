"""Reproduce the released policy from lane one's frozen events. No new diagnosis model."""
from .common import *
from .deploy import audited
from .endpoint import CHOICES,OFF
from collections import defaultdict,Counter
from functools import lru_cache

def available(o):
    return None if not o['math'] or o['partial'] else o['math']
def query(folder,sample_id,current_question_id,cutoff,task,version):
    assert task=='opening' and version=='lock01+choices03'
    result,=[row for row in rows(use(folder,'states.jsonl')) if row['sample_id']==sample_id]
    assert result['current_question_id']==current_question_id and result['cutoff']==cutoff and result['task']==task and result['version']==version
    return result
def run(out,deploy):
    m=read(use(deploy,'info.json'));origin=read(use(m['source'],'report.json'))
    panel=rows(use(m['source'],'public.jsonl'))
    plans=CHOICES/'dev_policy.jsonl'
    assert sha(plans)==origin['sources'][str(plans)]
    files=[audited(k+'.jsonl') for k in ['bank','events','outcomes_A','people']]
    inventory,ev,observed,people=map(rows,files)
    items={e['q']:e for e in inventory}
    y=[];hist=defaultdict(list)
    for i,(e,z) in enumerate(zip(ev,observed,strict=True)):
        assert e['i']==i==z['i'] and e['t']==z['reveal'] and z['miss'] in (0,1)
        assert i==199*(e['u']-1)+e['pos']-1
        y.append(1-z['miss'])
        if e['first']:hist[e['u']].append(e)
    assert len(y)==700*199
    paths={q:set(a['paths']) for q,a in items.items()}
    branches={q:{t.rsplit(' > ',1)[0] for t in r if len(t.split(' > '))>=4} for q,r in paths.items()}
    @lru_cache(None)
    def weight(q,h):return 1. if paths[q]&paths[h] else .5 if branches[q]&branches[h] else 0.
    def state(u,q,t):
        grouped=defaultdict(list);related=defaultdict(list)
        for a in hist[u]:
            if a['t']>=t or a['cluster']==items[q]['cluster']:continue
            grouped[a['t']].append(y[a['i']])
            w=weight(q,a['q'])
            if w:related[a['t']].append((w,a['i']))
        batch=[]
        for s in sorted(related)[-5:]:
            b=related[s]
            batch.append(dict(t=s,ids=[k for w,k in b],w=max(w for w,k in b),
                  rate=sum(w*y[k] for w,k in b)/sum(w for w,k in b)))
        return dict(total=sum(sum(v)/len(v) for v in grouped.values())/len(grouped) if grouped else .75,n=len(grouped),
                    batches=batch,weight=sum(v['w'] for v in batch),success=sum(v['w']*v['rate'] for v in batch))
    states=[];seen=[];brief=[];per=rows(OFF/'official/inputs.jsonl')
    for a,x,r in zip(panel,rows(plans),per,strict=True):
        u,q,t=x['u'],x['q'],x['t'];person=people[u-1]
        assert r['_key']==x['id']==a['id']==person['sample_id']
        assert (u,q,t)==(a['u'],a['q'],a['time'])==(person['u'],person['q'],person['t'])
        now=state(u,q,t)
        assert now==x['current']
        other=now
        if x['donor'] is not None:
            assert now['weight']>0 and 1<=x['donor']<=420 and x['donor']!=u
            other=state(x['donor'],q,t)
            assert other==x['donor_state'] and other['weight']>0
        else:assert x['donor_state'] is None
        score=lambda z:(2*now['total']+z['success'])/(2+z['weight'])
        preds=dict(total=now['total'],own=score(now),other=score(other))
        assert preds==x['score']
        assert {k:'ask' if v>=.75 else 'hint' for k,v in preds.items()}==a['choice']==x['choice']
        evidence=[]
        for s in now['batches']:
            for idx in s['ids']:
                e=ev[idx]
                assert e['u']==u and e['first'] and e['t']==s['t']<t
                path=e['q'];orig=r['history_info'][e['pos']-1]
                assert orig.startswith('['+path+']') and orig.endswith('结果: '+('正确' if y[idx] else '错误'))
                assert orig.rsplit('时间: ',1)[-1].splitlines()[0]==e['t']
                same=sorted(paths[q]&paths[path]);cross=sorted(branches[q]&branches[path])
                assert same or cross
                evidence.append(dict(i=idx,pos=e['pos'],q=path,time=e['t'],observed=y[idx],
                                    source='same_path' if same else 'parent_path',support=same or cross,
                                    cluster=e['cluster'],weight=weight(q,path)))
        bound=[]
        for z in a['cards'][1]:
            tags=[]
            for pos in z['positions']:
                j=(u-1)*199+pos-1;e=ev[j]
                assert (e['q'],e['t'],y[j])==(z['q'],z['time'],z['correct']) and e['t']<t
                tags.append(j)
            bound.append(dict(**z,events=tags))
        linked_ids={j for z in bound for j in z['events']}&{v['i'] for v in evidence}
        kind='no_matched_history' if not evidence else 'split_records' if not linked_ids else 'shared_evidence'
        m0=items[q];detail=available(m0)
        state_row=dict(sample_id=x['id'],current_question_id=q,cutoff=t,task='opening',version='lock01+choices03',
            overall=now['total'],batches=now['n'],related=now['batches'],evidence=evidence,clusters=len({e['cluster'] for e in evidence}),
            selection_index=preds['own'],opening=a['choice']['own'],uncertainty='not_estimated',availability=kind,
            structural_proxy=detail,status='image_not_supplied' if m0['image'] else 'partial' if m0['partial'] else 'legacy' if detail else 'unavailable',
            history_card=bound,common_events=sorted(linked_ids))
        states.append(state_row)
        compact=dict(idx=a['idx'],u=u,q=q,reason=kind,available=bool(evidence),matched=x['donor'] is not None,link=bool(linked_ids),
          n=len(evidence),batches=len(now['batches']),support=sum(e['observed'] for e in evidence),switch=a['choice']['own']!=a['choice']['total'],
          control=a['choice']['own']!=a['choice']['other'],image=m0['image'],operation=detail['operation'] if detail else None)
        brief.append(compact)
    lines(out/'states.jsonl',states);lines(out/'samples.jsonl',brief)
    summary=dict(n=len(brief),deploy=deploy,counts=Counter(z['reason'] for z in brief),
        counters={k:sum(v[k] for v in brief) for k in ['available','matched','link','n','switch','control']},
        split={k:Counter(v['reason'] for v in brief if v[k]) for k in ['switch','control']},version='lock01+choices03',choices=sha(plans),
        sources={str(f):sha(f) for f in files},sha=sha(out/'states.jsonl'),api=0,steps=0)
    print({k:v for k,v in summary.items() if k!='sources'})
    write(out/'info.json',summary)
