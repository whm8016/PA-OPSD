"""Evaluate only after blind predictions, and verify exact event support before joining old targets."""
from pathlib import Path
import csv,json,sys
from collections import Counter
from .live_data import SRC,V
from .live_gpu import ROOT,sha,read,rows,dump
from .live import fields,cc
from .official_implicit import corroborate
from .cardpool import lines
from ..diagnosis_probe.offline import summary

def metrics(gold,picks):
    pairs=[(set(g),set(c)) for g,c in zip(gold,picks,strict=True) if g]
    return dict(n=len(picks),people=len(pairs),refs=sum(len(g) for g,c in pairs),
        offers=sum(map(len,picks)),by_size=Counter(map(len,picks)),hit=sum(len(g&c) for g,c in pairs),
        any=sum(bool(g&c) for g,c in pairs),all=sum(g<=c for g,c in pairs),exact=sum(g==c for g,c in pairs),
        extras=sum(len(c-g) for g,c in pairs))

def run(out):
    base=out.parent
    rel=base/'release02'
    assert all(sha(rel/p)==s for p,s in read(rel/'status.json')['generated'].items())
    dump(out/'config.json',dict(script=sha(Path(__file__)),api=0,frozen=sha(rel/'status.json'),align=sha(base/'align03/status.json')))
    public={x['sample_id']:cc.unpack(x) for x in rows(ROOT/'pool01/public.jsonl')}
    result={}
    for part in ('train','dev'):
        compact=rows(rel/(part+'_compact.jsonl'))
        compatible=rows(rel/(part+'_sft420.jsonl'))
        ref=rows(base/f'align03/{part}.jsonl')
        orig=rows(ROOT/f'score01/{part}420.jsonl')
        gold=[x['gold'] for x in ref]
        method={'strict':[x['choices']['retain'] for x in orig],
                'top1':[[s['q'] for s in x['trace'][:1]] for x in compact],
                'top3':[[s['q'] for s in x['trace'][:3]] for x in compact],
                'compact':[x['chosen'] for x in compact],
                'initial':[x['chosen'] for x in rows(base/f'fit420/{part}.jsonl')]}
        both=[];events={};review=[];masked=Counter()
        for x,y,g,z in zip(compact,compatible,ref,orig,strict=True):
            assert x['id']==y['id']==g['id']==z['id']
            cur,h=public[x['id']]
            assert x['prefix']==y['prefix']==199 and x['chosen']==y['chosen']
            assert set(g['gold'])==set(z['prior']+z['same'])|({'1936'} if part=='dev' and g['i']==65 else {'3580'} if part=='dev' and g['i']==128 else set())
            pos=y['positions']+y['support']
            events[x['id']]=[h[i-1] for i in pos]
            both.append([fields(e)['qid'] for e in events[x['id']]])
            for t in (x,y):
                c=json.loads(t['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])
                assert c['可引用历史']+c.get('补充核对记录',[])==[h[i-1] for i in t['positions']+t['support']]
            extra=corroborate(g,x['positions'])
            links=[e for e in extra['links'] if e['pos'] in extra['supported_positions']]
            if g['gold']:
                masked.update(found=len(links),correct=sum(e['q'] in g['gold'] for e in links))
            review.append(dict(i=g['i'],id=x['id'],gold=g['gold'],old=z['choices']['retain'],compact=x['chosen'],position=x['positions'],
                     tied=z['same'],missed=sorted(set(g['gold'])-set(x['chosen'])),supplement=both[-1][len(x['positions']):],
                     status='明确题号' if g['gold'] else g['status'],implicit=[] if g['gold'] else links,
                     text=g['text'],countercheck=events[x['id']]))
        method['sft420_all']=both
        stats={k:metrics(gold,v) for k,v in method.items()}
        stats['mask_review']=masked
        stats['tie_hits']=sum(len(set(x['chosen'])&set(y['same'])) for x,y in zip(compact,orig))
        stats['first']=sum(bool(set(x['chosen'][:1])&set(g)) for x,g in zip(compact,gold))
        if part=='dev':
            target={x['sample_id']:x['target']['diagnosis'] for x in rows(SRC/'dev_references.jsonl')}
            diag=summary([target[x['id']] for x in compact],[x['prediction'] for x in compact])
            for m in diag['classes'].values():m['recall']=m['correct']/m['support']
            stats['diagnosis']=diag
            pilot=rows(base/'fit128/dev.jsonl')
            stats['pilot128']=metrics(gold,[t['chosen'] for t in pilot])
        else:
            targets={t['id']:t for t in rows(ROOT/'pack02/retain/sft420.jsonl')}
            support={t['id']:t['selected'] for t in rows(V/'freeze03/audit.jsonl')}
            misses=Counter();joined=[]
            for x in compatible:
                k=x['id']
                expected=[t['record'] for t in support[k]]
                misses.update({name:int(any(h not in events[k][:cap] for h in expected)) for name,cap in
                           [('compact',len(x['positions'])),('sft420',None)]})
                joined.append(dict(id=k,public=x['public'],prediction=x['prediction'],content=targets[k]['content']))
            assert len(joined)==420 and not misses['sft420']
            stats['missing_demonstrations']=misses
            lines(out/'sft420_evidence_checked.jsonl',joined)
        lines(out/(part+'.jsonl'),review)
        with (out/(part+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow('序号 标识 明确题号 旧卡 主卡 历史位置 同刻引用 主卡遗漏 兼容补充 对齐状态 隐式候选 金标原文 卡内事件'.split())
            for t in sorted(review,key=lambda v:v['i']):
                w.writerow([json.dumps(u,ensure_ascii=False) if isinstance(u,list) else u for u in t.values()])
        result[part]=stats
        print(part,stats['compact'],stats['mask_review'])
    dump(out/'summary.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
