"""Read-only cross-check of existing feedback, Content, IC and independent flags."""
from pathlib import Path
import json
R=Path('outputs/pa_opsd')
C=R/'clean420_20261222_r1/final02'
H=R/'history_alignment420_20261222_r1/audit02'
G=R/'gold_content420_20261222_r1'
I=R/'ic_20261221_r1/report01'
def many(f):return [json.loads(l) for l in f.read_text(encoding='utf-8-sig').splitlines()]
def get(f):return json.loads(f.read_text(encoding='utf-8-sig'))
T=R/'core26_20261221_r2'
B=R/'baseline128_20261222_r1/replay03'
W=R/'replay512_20261221_r1'

import hashlib, statistics as st, sys, traceback, re
from collections import Counter
from datetime import datetime
from ..instructional_correctness.prepare import sha,digest,messages,save,write
from ..opd_evolution_research import content_deck as deck

def timestamp(s):
    return datetime.fromisoformat(s.split('时间: ')[-1].splitlines()[0])

def average(rows, key):
    vals=[r[key] for r in rows if r[key] is not None]
    return dict(valid=len(vals),missing=len(rows)-len(vals),mean=st.mean(vals) if vals else None)

def run(out):
    assert __debug__
    sc,refs=deck.source()
    ref={r['_key']:r['content'] for r in refs}
    v=get(C/'release.json')
    old=R/'matched420_bupt_20261215_r1/panel01/inputs/sft420.jsonl'
    assert sha(old)==v['original'] and sha(C/'sft420_clean_v1.jsonl')==v['sha256']
    assert sha(C/'evidence.jsonl')==v['artifacts']['evidence.jsonl']
    fit=get(R/'pedagogical_planning/structure128_20261220_r1/data01/panel.json')['fit']
    tr=[]
    for a,b,e,h in zip(many(old),many(C/'sft420_clean_v1.jsonl'),many(C/'evidence.jsonl'),many(H/'alignment.jsonl'),strict=True):
        assert a['id']==b['id']==e['id']==h['key'] and a['public']==b['public']
        assert a['prediction']==b['prediction'] and all(x['delta_seconds']>0 for x in e['events'])
        _,n,m=e['token_lengths']
        tr.append(dict(id=a['id'],i=e['i'],q=e['qid'],fit=a['id'] in fit,old=a['content'],short=b['content'],
            old_tokens=n,v1_tokens=m,tier=e['tier'],old_mentions=e['baseline']['history'],v1_chosen=bool(e['chosen']),
            outside=e['outside'],tie=h['tie'],content=None,ic=None))
    assert len(tr)==len({x['id'] for x in tr})==420 and sum(t['fit'] for t in tr)==len(set(fit))==128
    write(out/'train.jsonl',tr)
    summary=dict(train=dict(n=len(tr),old_tokens=sum(t['old_tokens'] for t in tr),v1_tokens=sum(t['v1_tokens'] for t in tr),
         at_most_half=sum(t['old_tokens']>=2*t['v1_tokens'] for t in tr),tier=Counter(t['tier'] for t in tr),
         old_mentions=sum(t['old_mentions'] for t in tr),v1_chosen=sum(t['v1_chosen'] for t in tr),
         old_over192=sum(t['old_tokens']>192 for t in tr)))
    dev=many(T/'data02/dev.jsonl')
    cfg=get(I.parent/'prep04/config.json')
    chk=get(T/'score01/verified.json')
    assert cfg['dev']==sha(T/'data02/dev.jsonl')
    assert cfg['upstream']==chk['cfg']['commit']==deck.UPSTREAM
    assert cfg['model']==chk['cfg']['model']==deck.MODEL
    assert cfg['endpoint']==chk['cfg']['url']==deck.GATEWAY
    assert len(dev)==len(ref)==len({d['id'] for d in dev})==140 and set(ref)=={d['id'] for d in dev}
    assert not {u.split('||')[0] for u in ref}&{x['id'].split('||')[0] for x in tr}
    devq=set()
    nh=0
    for d in dev:
        q,c=d['public'][1]['content'].split('\n学情记录\n')
        devq.add(q.splitlines()[1].strip('[]'))
        for z in json.loads(c.splitlines()[0])['可引用历史']:
            assert timestamp(z)<timestamp(q)
            nh+=1
    assert len(devq)==92 and not devq & {t['q'] for t in tr}
    summary['strict_dev_events']=nh
    save(out/'config.json',dict(fit=fit,dev=list(ref),scorer=chk['cfg'],cap320=get(T/'plan.json')['definition']['dev_budget'],
         cap512=get(W/'plan.json')['batch'],code=sha(Path(__file__)),api=0))
    assert sha(I/'scores.jsonl')==get(I/'verified.json')['sha256']['scores.jsonl']
    jobs={j['uid']:j['data'] for j in many(I.parent/'prep04/jobs.jsonl')}
    panel={}
    for a in many(I/'scores.jsonl'):
        j=jobs[a['uid']]
        assert digest(messages(j))==a['uid'] and j['GOLD']==ref[a['id']]
        panel[a['arm'],a['id']]={**a,'original':j['MODEL']}
    assert len(panel)==840
    write(out/'ic_original.jsonl',list(panel.values()))
    summary['ic_original']={}
    for arm in cfg['method']:
        items=[panel[arm,k] for k in ref]
        summary['ic_original'][arm]=dict(content=average(items,'content'),ic=average(items,'ic'),status=Counter(r['status'] for r in items))
    assert sha(W/'report01/scores.jsonl')==get(W/'delivery.json')['scores']
    rows=many(W/'report01/scores.jsonl')
    summary['length']={}
    for arm,source in get(W/'plan.json')['groups'].items():
        assert sha(Path(source['old']))==source['sha']
        items=sorted((r for r in rows if r['arm']==arm),key=lambda r:r['i'])
        assert len(items)==140
        for a,b,r in zip(many(Path(source['old'])),many(W/'full02/result'/f'{arm}.jsonl'),items,strict=True):
            p=panel[arm,r['id']]
            assert a['id']==b['id']==r['id'] and a['prompt']==b['prompt'] and a['prediction']==b['prediction']
            assert a['tokens']==b['tokens'][:len(a['tokens'])] and a['content']==r['old_text']==p['original']
            assert b['content']==r['new_text'] and r['old_ic']==p['ic'] and r['old_content']==p['content']
        pair=[r['ic']-r['old_ic'] for r in items if r['ic'] is not None and r['old_ic'] is not None]
        summary['length'][arm]=dict(content=average(items,'content'),ic=average(items,'ic'),status=Counter(r['status'] for r in items),
            old_limit=sum(not r['old_stop'] for r in items),changed=sum(not r['same'] for r in items),
            new_limit=sum(r['finish']!='eos' for r in items),ic_delta=st.mean(pair),n_pair=len(pair))
    write(out/'length.jsonl',rows)
    assert sha(T/'ratings01/verdicts.jsonl')==get(T/'ratings01/verified.json')['verdicts']
    assert sha(T/'patterns01/detail.jsonl')==get(T/'patterns01/verified.json')['files']['detail.jsonl']
    ratings={(x['id'],x['arm']):x for x in many(T/'ratings01/verdicts.jsonl')}
    detail={(x['id'],x['arm']):x for x in many(T/'patterns01/detail.jsonl')}
    assert len(ratings)==len(detail)==1120
    summary['core']={}
    records=[]
    prompts={}
    for arm in ['raw']+[f'b{i}' for i in range(7)]:
        f=T/f'score01/{arm}.jsonl'
        assert sha(f)==chk['files'][f.name]
        items=[]
        for d,a,r in zip(dev,many(T/f'{arm}_full01/result/responses.jsonl'),many(f),strict=True):
            k=d['id']
            x,y=ratings[k,arm],detail[k,arm]
            assert x['q']==r['q']==y['q'] and k==a['id']==r['id'] and x['response']==a['content']
            assert d['prediction']==a['prediction'] and prompts.setdefault(k,a['prompt'])==a['prompt']
            assert deck.bind(sc,sc._norm_text(a['content']),sc._norm_text(ref[k]))==r['key']
            if r['scores']:
                assert st.mean(r['scores'][j+'_score'] for j in ['history','strategy','coherence','comprehension'])==r['mean4']
            items.append(dict(**y,response=x['response'],empty=x['empty'],cap=x['cap'],content=r['mean4'],scores=r['scores']))
        plain=[r for r in items if r['text']]
        assert len(plain)==86
        rated=[r for r in items if r['content'] is not None]
        high=[r for r in rated if r['content']>=4]
        summary['core'][arm]=dict(n=len(items),content_n=len(rated),missing=140-len(rated),mean=average(items,'content')['mean'] if len(rated)==140 else None,
            words=st.mean(r['words'] for r in items),high=len(high),wrong_among_high=sum(r['wrong'] for r in high),
            **{key:sum(r[key] for r in items) for key in ['wrong','grounded','specific','empty','cap']},
            text={key:sum(r[key] for r in plain) for key in ['M','D','step','coverage']})
        records.extend(items)
    write(out/'dev.jsonl',records)
    save(out/'summary.json',summary)
    print('OK',len(tr),len(panel),len(rows),len(records))

if __name__=='__main__':
    out=R/'score_alignment420_20261222_r1'/sys.argv[1]
    out.mkdir(parents=True)
    try:run(out)
    except Exception:
        (out/'audit.log').write_text(traceback.format_exc(),encoding='utf8')
        save(out/'status.json',dict(ok=False,api=0))
        raise
    (out/'audit.log').write_text('Source verification and offline joins passed. No external calls.',encoding='utf8')
    save(out/'status.json',dict(ok=True,api=0,train=0,forward=0,files={p.name:sha(p) for p in out.iterdir()}))
