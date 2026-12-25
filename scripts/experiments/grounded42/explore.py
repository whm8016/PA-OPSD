"""Local-only paired records without raw student identifiers. Explicit original snippets and controls."""
import re,sys,json
from . import R,J,SRC,read,rows,sha,inputs,header,qid,card,dump
from .adapt import E
from .targets import guides

def lookup():
    d=R/'long01'
    archive=R/'longv01'
    meta=read(archive/'verified.json')
    assert sha(d/'summary.json')==meta['source'] and sha(archive/'inspected.jsonl')==meta['inspected']
    assert sha(d/'judged.jsonl')==read(d/'summary.json')['source']
    raw=rows(d/'judged.jsonl')
    out=[{k:None for k in x['methods']} for x in raw]
    for v in rows(archive/'inspected.jsonl'):
        assert raw[v['i']-1]['q']==v['q']
        ref=raw[v['i']-1]['methods'][v['method']]
        out[v['i']-1][v['method']]=dict(what=v['previous'],ok=v['correct'],q=v['old'],when=v['time'][:19],
            on=v['oncard'],why=v['reason'],rank=v['mark'],features=ref['domain']+ref['attr']+ref['leaf'])
    assert len(out)==128 and sum(bool(t) for x in out for t in x.values())==1005
    return out

def trace():
    d=R/'clean_fit01'
    assert sha(d/'result/rollouts.jsonl')==read(E/'locked.json')['source']
    assert sha(E/'boundaries.jsonl')==read(E/'locked.json')['boundaries']
    p=rows(E/'boundaries.jsonl');tr=rows(d/'result/rollouts.jsonl')
    seq=[]
    for x,y in zip(p,tr,strict=True):
        assert x['id']==y['id']
        t=y['response'].removesuffix('<|im_end|>')
        f=x['bad']
        k=f['char'][0] if f else len(t)
        b=f['char'][1] if f else k
        seq.append(dict(risk=x['risk'],reason=x['note'],prefix=t[:k],frag=t[k:b],tail=t[b:],
                       token=f['start']+1 if f else None,step=(x['i']-1)//4+1))
    assert len(seq)==128
    return seq

def train():
    a,b,_=inputs()
    match=rows(R/'targets/matches.jsonl')
    states=rows(R/'targets/stats.jsonl')
    cond=rows(E/'conditions.jsonl')
    detail=rows(R/'targets/review.jsonl')
    facts=read(R/'revision/facts.json')
    source={x['i']:x for x in rows(E/'sources.jsonl')}
    data=[]
    table=guides()
    lm=lookup();tr=trace()
    for i,(x,y,t,m,s,r,f) in enumerate(zip(a,b,detail,match,states,cond,facts,strict=True),1):
        assert all(x['id']==k['id'] for k in [y,t,m,s,r,f])
        assert t['old']==y['content']
        link=m['selected']
        mapping=link['kind']+' · '+link['bridge'] if link else '没有核准的联系。经验候选让教师从当前题起步。'
        case=dict(i=i,q=qid(x),now=header(x),history=card(x)['可引用历史'],prediction=x['prediction'],
            original=x['content'],draft=t['old'],revised=t['visible'],accepted=t['content'],seen=f['old_dk'],
            review=t['reason'],action=t['action'],finish=t['finish'],image=f['image'],n=[t['old_n'],t['new_n']],
            note=f['given'] if f['patched'] else None,analysis=f['analysis'] if f['patched'] else None,idref=link['old'] if link else None,
            relation=mapping,math=table[qid(x)],state=s['text'],stat=[s['total_strict'],s['eligible'][1]],
            evidence='排除本人、同类题面和相同切入点后，参考了 '+str(len(r['sources']))+' 份其他学生的训练稿。',risk=r['reason'],
            search=lm[i-1],sample=tr[i-1],
            advice=r['hint'],example=source[i]['quote']+'。'+source[i]['reason'] if i in source else None)
        data.append(case)
    assert len(data)==128
    return data

def development(out):
    v=read(out/'stats.json')
    assert v['answers']==sha(out/'answers.jsonl')
    responses=rows(out/'answers.jsonl')
    dev=inputs()[2];by=[]
    groups={}
    for k,a in v['annotations'].items():
        groups.setdefault(a['lock'],[]).append(k)
    for i,(x,y) in enumerate(zip(dev,responses,strict=True),1):
        assert y['id']==x['id'] and y['q']==qid(x) and y['i']==i
        rn={}
        for arm in v['groups']:
            obj=y[arm];m=obj['mark'];grades=obj['scores']
            rn[arm]=dict(content=obj['content'],n=obj['tokens'],code=m['code'] if m else None,
                score=sum(grades[s] for s in ('history_score','strategy_score','coherence_score','comprehension_score'))/4 if grades else None,
                grades=[grades[s] for s in ('history_score','strategy_score','coherence_score','comprehension_score','overall_score')] if grades else None)
        notes=[]
        for batch in groups.values():
            keys=sorted(batch,key=lambda k:y[k]['mark']['masked_index'])
            assert all(y[key]['mark']['masked_index']==index for index,key in enumerate(keys))
            memo=y[keys[0]]['mark']['note']
            assert all(y[k]['mark']['note']==memo for k in keys)
            notes.append(dict(arms=keys,text=memo))
        by.append(dict(i=i,q=y['q'],now=header(x),history=card(x)['可引用历史'],prediction=x['prediction'],
            image=y['image'],answers=rn,comments=notes))
    assert len(by)==140
    return by,v

def cross_check(out,d,t,probe=None,recall=None):
    info={}
    for folder in ('context','phrases'):
        f=out/folder/('proof.json' if folder=='context' else 'stats.json')
        if not f.exists():continue
        info[folder]=sha(f)
        cfg=read(f)
        assert cfg['source']==sha(out/'stats.json')
        if folder=='context':
            from .judge import deck
            sc,old=deck.source()
            refs={x['_key']:sc._norm_text(x['content']) for x in old}
            expert=f.parent/'expert.jsonl'
            assert cfg['reference']==deck.REFERENCE and cfg['results']['expert']['sha']==sha(expert)
            for x,y,z in zip(d,rows(expert),inputs()[2],strict=True):
                assert x['i']==y['i'] and x['q']==y['q']
                tags=y['used']
                notes=[]
                for k in tags['brackets']:
                    if k==x['q']:continue
                    why=next((label for key,label in [('on','公开卡可见'),('same_time','仅与当前题同刻'),
                        ('missing','未查到记录'),('eligible','更早但卡外')] if k in tags.get(key,[])),None)
                    assert why
                    notes.append([k,why])
                x.update(expert=refs[z['id']],notes=notes,outside=y['metrics']['outside'])
        if folder=='phrases':
            for key,meta in cfg['stats'].items():
                p=f.parent/(key+'.jsonl')
                assert meta['sha']==sha(p)
                for x,y in zip(d,rows(p),strict=True):
                    assert x['i']==y['i'] and x['q']==y['qid']
                    x['answers'][key]['stale']=[[v['old'],int(v['seconds']//86400)] for v in y['refs'] if v['seconds']>=86400]
    if probe:
        p=R/probe/'rows.jsonl'
        assert sha(p)==read(p.parent/'stats.json')['source']
        info['check']=sha(p)
        for x,y in zip(t,rows(p),strict=True):
            assert x['i']==y['i'] and x['q']==y['q'] and y['risk']==x['sample']['risk']
            x['sample']['probe']={k:[v.get('fault'),v['question']] for k,v in y['arms'].items()}
            x['sample']['changed']=y['shift']
        if 'process' in t[0]['sample']['probe']:
            src=R/'focused01'
            lock=read(src/'locked.json')
            assert sha(src/'locked.json')==read(p.parent/'stats.json')['locked']
            assert sha(src/'links.jsonl')==lock['links']
            for x,link in zip(t,rows(src/'links.jsonl'),strict=True):
                assert x['i']==link['i'] and x['q']==link['q'] and link['sent']
                x['specific']=dict(hint=lock['hint'],plain=lock['control'],clusters=link['clusters'])
    if recall:
        p=R/recall/'summary.json'
        info['recall']=sha(p)
        for mode,stats in read(p)['mode'].items():
            for k,m in stats['arms'].items():
                file=p.parent/(mode+'_'+k+'.jsonl')
                assert sha(file)==m['sha']
                for x,y in zip(d,rows(file),strict=True):
                    assert x['i']==y['i'] and x['q']==y['q']
                    x['answers'][k][mode]=[dict(q=v['id'],truth=v['real']['target'],gap=v['real']['gap'],
                         diff=v['flip']['gap'] if 'flip' in v else None) for v in y['answers']]
    return info

def publish(out,probe=None,recall=None,reasons=None):
    d,v=development(out)
    t=train()
    extra=cross_check(out,d,t,probe,recall)
    if reasons:
        from .reasons import attach
        extra['reasons']=attach(reasons,out,d)
    path=out/'逐人对照.html'
    data=dict(train=t,dev=d,groups=v['groups'],means={k:r['mean']['mean4'] if 'mean' in r else None for k,r in v['stats'].items()},
            coverage=read(R/'long01/summary.json')['groups'],stats={k:r.get('local') for k,r in v['stats'].items()})
    content=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    assert not re.search(r'\d+\|\|[a-f0-9]{44,}',content)
    page=(SRC/'records.html').read_text('utf8')
    assert page.count('/*records*/null')==1
    doc=page.replace('/*records*/null',content.replace('<',r'\u003c').replace('\u2028',r'\u2028').replace('\u2029',r'\u2029'))
    if not path.exists():path.write_bytes(doc.encode())
    assert path.read_text('utf8')==doc
    info=dict(html=sha(path),stats=sha(out/'stats.json'),train=128,dev=140,answers=len(v['groups'])*140,
              build=sha(SRC/'explore.py'),template=sha(SRC/'records.html'),retrieval=sha(R/'longv01/verified.json'),
              probe=sha(E/'locked.json'),extra=extra)
    if not (out/'explorer.json').exists():dump(out/'explorer.json',info)
    assert read(out/'explorer.json')==info
    print(path,info)
if __name__=='__main__':publish(R/sys.argv[1],*(None if s=='-' else s for s in sys.argv[2:]))
