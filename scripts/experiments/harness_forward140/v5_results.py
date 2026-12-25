"""Join human-readable claim audits only after the original generation has been sealed."""
from .v5_run import R,V,NEW,read,rows,dump,save,sha,records
from ..history_retrieval420.v5_visibility import parse,POS,HIST
from ..opd_evolution_research import content_deck as deck
from pathlib import Path
from collections import Counter
import csv,re,sys,numpy as np
from statistics import mean
out=Path(sys.argv[1]);stream=R/'stream01'
grade=R/sys.argv[2];extra=R/sys.argv[3];delta=R/sys.argv[4]
arms=['full','first','main','candidate']
fail=set('RPQXTMCK')
names=['history_score','strategy_score','coherence_score','comprehension_score','overall_score']
def label(code,note,n):
    m=re.fullmatch(r'([NH])([0-6]*)([RPQXTMCKUDWJ]*)',code)
    assert m and all(int(i)<=n for i in m[2]),(code,n)
    assert not (m[1]=='N' and m[2])
    bad=bool(set(m[3])&fail)
    if bad or 'U' in code:assert note.strip(),code
    return '无依据' if bad else '待定' if 'U' in code else '未引用' if code[0]=='N' else '可支持'
def marks(p):
    out={}
    for s in p.read_text('utf-8-sig').splitlines():
        if not s.strip():continue
        tag,code,*note=s.split(None,2)
        assert tag not in out
        out[tag]=(code,note[0] if note else '')
    return out
def ingest():
    assert read(stream/'status.json')['receipt']
    original=rows(V/'history01/annotated.jsonl')
    full={(x['i'],'full'):(x['code'],x['note']) for x in original}
    blind={}
    for key in 'ABC':
        v=marks(R/f'review{key}/marks.txt')
        assert not set(blind)&set(v)
        blind.update(v)
    inputs={}
    for k in range(10,141,10):
        ready=read(stream/f'ready{k}.json')
        assert ready['sha']==sha(stream/f'block{k}.jsonl') and ready['blind']==sha(stream/f'blind{k}.jsonl')
        for z in rows(stream/f'block{k}.jsonl'): inputs[z['i'],z['arm']]=z
        for m,t in zip(rows(stream/f'key{k}.jsonl'),rows(stream/f'blind{k}.jsonl'),strict=True):
            assert m['label']==t['label']
            mark=blind.pop(m['label'])
            for arm in m['arms']:
                loc=(m['i'],arm);x=inputs[loc]
                assert t['answer']==x['content'] and t['events']==records(x) and loc not in full
                full[loc]=mark
    assert not blind and len(inputs)==len(full)==420
    reviewed=marks(R/'reviewDelta/marks.txt')
    for x,y in zip(rows(R/'candidate02/dev.jsonl'),rows(delta/'answers.jsonl'),strict=True):
        assert x['id']==y['id']
        idx=y['i'];loc=(idx,'candidate')
        inputs[loc]=dict(**{**y,'public':x['public'],'arm':'candidate','stopped':y['tokens'][-1] in [151643,151645]})
        if y['source']=='baseline':
            z=inputs[idx,'full']
            assert x['public']==z['public'] and y['tokens']==z['tokens'] and y['content']==z['content']
            full[loc]=full[idx,'full']
        else:full[loc]=reviewed.pop(str(idx))
    assert not reviewed
    return original,inputs,full
def build():
    base,inputs,labels=ingest()
    sc,refs=deck.source()
    gold={r['_key']:sc._norm_text(r['content']) for r in refs}
    scores={(x['i'],x['arm']):x for x in rows(grade/'results.jsonl')}
    scores.update({(x['i'],'candidate'):x for x in rows(extra/'results.jsonl')})
    assert len(scores)==len(inputs)==len(labels)==560
    results=[];conflicts=[];md={}
    for i,b in enumerate(base,1):
        assert b['i']==i
        same={}
        for arm in arms:
            z=inputs[i,arm];g=scores[i,arm];code,note=labels[i,arm]
            assert z['id']==b['id']==g['id'] and z['prediction']==b['pred']
            assert g['pred']==sc._norm_text(z['content']) and g['gold']==gold[z['id']]
            assert g['key']==deck.bind(sc,g['pred'],g['gold'])
            result=g['result']
            if result:assert result['key']==g['key']
            vals=result.get('scores') or {}
            if vals: assert set(vals)==set(names) and all(1<=v<=5 for v in vals.values())
            current,card,_=parse(z['public'])
            assert current.strip()=='当前题\n'+b['current']
            cat=label(code,note,len(card[HIST]))
            if arm=='full':
                assert cat==b['category'] and z['content']==b['content'] and vals==b['scores'] and card[HIST]==b['history']
            pair=(z['content'],tuple(card[HIST]))
            if pair in same and same[pair]!=cat:
                conflicts.append(dict(i=i,arm=arm,category=cat,previous=same[pair],mark=code,note=note))
                # The same public message and identical reply use the existing V4
                # audit in all arms. Retain the alternate reading for sensitivity.
                assert z['public']==inputs[i,'full']['public'] and z['tokens']==inputs[i,'full']['tokens']
                code,note=labels[i,'full']
                cat=label(code,note,len(card[HIST]))
            same[pair]=cat
            row=dict(i=i,id=b['id'],qid=b['q'],arm=arm,current=b['current'],prediction=b['pred'],gold_diag=b['gold'],positions=card[POS],history=card[HIST],reply=z['content'],n=len(z['tokens']),prompt=len(z['prompt']),stopped=z['stopped'],mark=code,note=note,category=cat,risk=int(cat=='无依据'),unknown=int(cat=='待定'),cited=int(cat!='未引用'),supported=int(cat=='可支持'),strict=int(bool(set('RX')&set(code))),direct=int('D' in code),scores=vals,content=mean(vals[k] for k in names[:4]) if vals else None)
            results.append(row);md[i,arm]=row
    save(out/'rows.jsonl',results)
    dump(out/'same_input_review.json',conflicts)
    def summary(arm):
        s=[md[i,arm] for i in range(1,141)];valid=[z for z in s if z['scores']]
        return dict(n=len(s),valid=len(valid),mean=mean(z['content'] for z in valid) if valid else None,
            dimensions={k:mean(z['scores'][k] for z in valid) if valid else None for k in names},
            categories=Counter(z['category'] for z in s),flags={k:sum(k in z['mark'] for z in s) for k in 'RPQXTMCKDU'},
            prompt=mean(z['prompt'] for z in s),length=mean(z['n'] for z in s),empty=sum(not z['reply'].strip() for z in s),
            truncated=sum(not z['stopped'] for z in s),cited=sum(z['cited'] for z in s),
            same_text=sum(z['reply']==md[z['i'],'full']['reply'] for z in s),history_count=sum(len(z['positions']) for z in s))
    q,idx=np.unique([str(z['q']) for z in base],return_inverse=True)
    assert len(q)==92
    rng=np.random.default_rng(42)
    weights=np.stack([np.bincount(x,minlength=len(q)) for x in rng.integers(len(q),size=(20000,len(q)))])
    def paired(arm):
        r={}
        for field in ['content','risk','strict','supported','unknown','cited','direct','n']:
            diffs={i:md[i,arm][field]-md[i,'full'][field] for i in range(1,141) if md[i,arm][field] is not None}
            valid=np.array([i in diffs for i in range(1,141)])
            totals=np.bincount(idx,weights=[diffs.get(i,0) for i in range(1,141)])
            count=weights@np.bincount(idx,weights=valid.astype(int));keep=count>0
            ci=np.quantile((weights[keep]@totals)/count[keep],[.025,.975]).tolist() if keep.any() else None
            r[field]=dict(n=len(diffs),delta=mean(diffs.values()) if diffs else None,ci=ci,up=[i for i,d in diffs.items() if d>0],down=[i for i,d in diffs.items() if d<0])
        return r
    overall={a:summary(a) for a in arms};pairs={a:paired(a) for a in arms[1:]}
    assert overall['full']['mean']==2.8875 and overall['full']['categories']['无依据']==18
    dump(out/'status.json',dict(summary=overall,paired=pairs,same_input_disagreements=conflicts))
    with (out/'逐人对照.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['开发行号','当前题','输入版本','历史位置','首答','Content','历史核对','说明','正文词元含结束符','自然结束'])
        for t in results:w.writerow([t[k] for k in ['i','qid','arm','positions','reply','content','category','note','n','stopped']])
    print(overall)
sources=[Path(__file__),V/'history01/annotated.jsonl',stream/'status.json',R/'candidate02/dev.jsonl',delta/'answers.jsonl',grade/'results.jsonl',extra/'results.jsonl']+[R/f'review{key}/marks.txt' for key in ['A','B','C','Delta']]
dump(out/'config.json',dict(sources={str(p):sha(p) for p in sources},bootstrap=20000,seed=42,api=0,gpu=0))
build()
