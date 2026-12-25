"""Measure strict recall and question-pair relevance only after freezing the retrieval."""
from .cardpool import *
from ..clean420 import source
from collections import Counter
import sys,re
def pack(a,b):return (a.split('知识点:')[0],b.split('知识点:')[0])
def measure(out):
    p=D/sys.argv[2];k=D/sys.argv[3]
    assert sha(k/'selection.jsonl')==read(k/'status.json')['selection'] and sha(p/'public.jsonl')==read(k/'config.json')['pool']
    gold={r['_key']:r['content'] for r in rows(H.parent/'human_an_updated.jsonl')}
    assert all(x['content']==gold[x['id']] for x in source())
    used={x['id']:[a['record'] for a in x['selected']]for x in rows(V/'freeze03/audit.jsonl')}
    pairs=list(rows(k/'blinded.jsonl'))
    review={};positive={}
    for l in (k/'paired_review.txt').read_text(encoding='utf8').splitlines():
        z,*ids=l.split()
        for j in map(int,ids):
            assert 0<j<=len(pairs) and j not in positive
            positive[j]=z
    for j,(q,t) in enumerate(pairs,1):
        key=pack(q,t)
        assert key not in review
        review[key]=positive.get(j,'')
    lines(out/'pairs.jsonl', [dict(pair=j,current=q,past=t,link=review[pack(q,t)])for j,(q,t)in enumerate(pairs,1)])
    dump(out/'config.json',dict(code=sha(Path(__file__)),gold=sha(H.parent/'human_an_updated.jsonl'),audit=sha(V/'freeze03/audit.jsonl'),review=sha(k/'paired_review.txt'),selection=sha(k/'selection.jsonl'),bootstrap=10000,seed=42))
    panel=list(rows(p/'public.jsonl'));pred=list(rows(k/'selection.jsonl'))
    summary={}
    details=[]
    for split in ('sft420','dev'):
        base=Counter()
        metrics={m:Counter() for m in pred[0]['choices']}
        batch=[]
        for x,r in zip(panel,pred,strict=True):
            if x['split']!=split:continue
            assert r['id']==x['id']
            h=x['past'];f=fields(x['now']);q=f['qid'];raw=gold[x['id']]
            refs=set(re.findall(r'\[(\d+)\]',raw))-{q}
            e=[fields(t)for t in h]
            avail={v['qid'] for v in e if v['date']<f['date'] and v['result'] in ('正确','错误')}
            tie={v['qid'] for v in e if v['date']==f['date']}
            a=refs&avail;b=(refs-a)&tie;u=refs-a-b
            orig={e[j-1]['qid'] for j in r['choices']['old']}
            assert orig<=avail
            missing=a-orig
            oldlen=len(r['choices']['old'])
            eligible=[(i,z)for i,z in enumerate(e,1) if z['date']<f['date'] and z['result'] in ('正确','错误') and set(f['concepts'])&set(z['concepts'])]
            rawpool={v['qid']for i,v in eligible}
            base.update(dict(n=1,refs=len(refs),with_refs=bool(refs),all_found=bool(refs) and not u,prior=len(a),prior_people=bool(a),same_only=len(b),same_people=bool(b),unmatched=len(u),outside=bool(refs-orig),missed=len(missing),miss_people=bool(missing),both=bool(b and missing),miss_filter=len(missing-rawpool),miss_rank=len(missing&rawpool),slots_free=bool(missing and oldlen<4),free_fits_all=bool(missing and oldlen+len(missing)<=4),free_upper=min(4-oldlen,len(missing)),repeat_refs=sum(sum(z['qid']==v and z['date']<f['date'] for z in e)>1 for v in a),orig_ever_tie=len(a&tie)))
            for num in a:
                hits=[(j,z)for j,z in eligible if z['qid']==num]
                if hits:
                    j,z=hits[-1]
                    base['prior_right_latest']+=z['result']=='正确'
                    if num in missing:
                        base['miss_right_latest']+=z['result']=='正确'
                        before=[(s,t)for s,t in eligible if t['result']==z['result']]
                        base['miss_latest_same_result']+=j==before[-1][0]
                        base['miss_in_latest_time_group']+=z['date']==before[-1][1]['date']
            outputs={}
            for m,js in r['choices'].items():
                c=metrics[m]
                old=[h[j-1]for j in js];qs={e[j-1]['qid'] for j in js}
                assert all(e[j-1]['date']<f['date']for j in js)
                links=[review[pack(x['now'],t)]for t in old] if split=='dev' and m in ('old','structural','append') else []
                hit=len(a&qs);gained=len(missing&qs);lost=len(a&orig-qs)
                c.update(dict(records=len(js),empty=not js,chars=sum(len(t)for t in old),hits=hit,any=hit>0,all=bool(a) and hit==len(a),rawall=bool(refs) and refs<=qs,gain=gained,loss=lost,gain_users=gained>0,loss_users=lost>0,changed=old!=x['card']['可引用历史'],related=sum(bool(v) for v in links),related_people=any(links),new_related=any(links) and not any(outputs['old']['links']) if m!='old' else False,drop_related=not any(links) and any(outputs['old']['links']) if m!='old' else False,same_q=int(q in qs),invalid_v2=int(any(t not in old for t in used.get(x['id'],[])))))
                outputs[m]=dict(ids=[e[j-1]['qid'] for j in js],hits=hit,gained=gained,lost=lost,links=links)
            batch.append(dict(split=split,i=x['i'],id=x['id'],q=q,raw=raw,prior=sorted(a),tied_only=sorted(b),unmatched=sorted(u),missed=sorted(missing),methods=outputs))
        diffs={}
        rng=np.random.default_rng(42)
        _,ix=np.unique([t['q']for t in batch],return_inverse=True)
        index=rng.integers(0,ix.max()+1,size=(10000,ix.max()+1))
        den=np.bincount(ix,weights=[len(t['prior']) for t in batch])[index].sum(axis=1)
        for m,c in metrics.items():
            nums=np.bincount(ix,weights=[t['methods'][m]['hits']-t['methods']['old']['hits']for t in batch])[index].sum(axis=1)
            diffs[m]=list(np.quantile(100*nums/den,[.025,.975]))
        summary[split]=dict(base=base,methods=metrics,ci=diffs)
        details.extend(batch)
        print(split,dict(base))
        for m,c in metrics.items():print(m,*(c[t] for t in 'records empty hits any all gain loss related related_people invalid_v2'.split()))
    lines(out/'comparison.jsonl',details)
    dump(out/'summary.json',summary)
    return dict(api=0,gpu=False,rows=len(details),summary=sha(out/'summary.json'),comparison=sha(out/'comparison.jsonl'))
if __name__=='__main__':run(measure)
