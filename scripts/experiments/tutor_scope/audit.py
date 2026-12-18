"""Independent loss, source, drift and side-effect audit. No new scoring requests."""
import random,sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from .pack import rows,load,dump,digest,write,card
from .fit import features,SEEDS
from .transfer import ids
from .score import boot

def drift(root):
    raw={}
    for group in ['base','sft']:
        raw[group]={t['i']:t for t in rows(root/f'tally01/{group}.jsonl')}
    idx=list(raw['sft'])
    assert len({t['q'] for t in raw['sft'].values()})==len(idx)==50
    result={}
    for k in ['early','transition','peer_3','frozen_3','plain_3','all','sentence']:
        A,B=[np.array([raw[group][j]['values'][k] for j in idx]) for group in raw]
        a,b=[set(i for i,z in zip(idx,U) if z[1]==1) for U in [A,B]]
        result[k]=dict(base=A.sum(0).round(5).tolist(),sft=B.sum(0).round(5).tolist(),
                delta=[boot([raw['base'][i]['q'] for i in idx],delta) for delta in (B-A).T[:3]])
        if k=='early':
            result[k].update(new_loss=sorted(b-a),avoided_loss=sorted(a-b),two_sided_p=float(binomtest(len(b-a),len(b^a)).pvalue))
    return result
def run(out):
    out.mkdir();root=out.parent
    tr=rows(root/'pack01/train.jsonl')
    dev=rows(root/'pack01/dev.jsonl')
    lookup={(a['i'],a['arm']):a for a in tr}
    assert not set(t['stem'] for t in tr)&set(t['stem'] for t in dev)
    folds={}
    for x in rows(root/'pack01/pairs.jsonl'):
        assert folds.setdefault(x['stem'],x['fold'])==x['fold']
    checks={};review=[]
    for source,where in [('pack01','fit01'),('transfer01','transfer01')]:
        pairs=rows(root/source/'pairs.jsonl')
        blocked=[r for r in pairs if folds[r['stem']]]
        if source=='transfer01':assert not blocked
        for t in pairs:
            a=lookup[t['i'],t['arm']]
            if where=='fit01':
                assert t['left']==a['c'][t['pos']] and t['right']==a['c'][t['neg']]
            else:
                assert t['left']==a['c'][t['j']] and t['right']==a['c'][t['k']]
                for key in ['pos','neg']:
                    p=t[key];b=lookup[p['i'],p['arm']]
                    assert a['q']==b['q'] and a['i']!=b['i'] and ids(a) and ids(b) and not ids(a)&ids(b)
        audit=[r for r in pairs if not folds[r['stem']]]
        random.Random(1216).shuffle(audit)
        for j,r in enumerate(audit[:20]):
            a=lookup[r['i'],r['arm']]
            comment='旧事与教学' if source=='pack01' else '旧事与转场'
            if source=='pack01' and j in (1,4,10,13):comment='后者仅是引导或过程词'
            if source=='transfer01':
                if j in (6,11,16,17):comment='错标，前者已经涉及当前题'
                if j in (5,10,14):comment='前者是跨题比较，归属有歧义'
            review.append(dict(source=source,j=j,check=comment,pair=r,original=a['text']))
        f=root/where
        info=load(f/'done.json')
        assert all(digest(f/k)==v for k,v in info['hashes'].items())
        W=np.load(f/'heads.npz')
        events={e['name']:e for e in rows(f/'events.jsonl')}
        grad=[];n=24 if where=='fit01' else 16;mode='dynamic' if n==24 else 'peer'
        for name,e in events.items():
            p=[pairs[j] for j in e['sel']]
            assert not any(folds[t['stem']] for t in p)
            assert len(set(t['i'] for t in p))==len(p)
            if name!='all':
                assert len(p)==n*int(name[-1])
                for j in range(0,len(p),n):assert len(set(t['stem'] for t in p[j:j+n]))==n
            X=features([t[k] for t in p for k in ('left','right')])
            w=W[name];res=X@w-np.tile([1,-1],len(p))
            g=X.T@res+w
            grad.append(float(np.linalg.norm(g)))
            assert grad[-1]<1e-8 and abs(.5*(res@res+w@w)-e['check']['end'])<1e-8
        changed=[]
        for seed in SEEDS:
            for epoch in [1,2,3]:
                a,b=[events[f'{k}_{seed}_{epoch}']['sel'] for k in [mode,'frozen']]
                if epoch<3:assert a==b
                else:changed.append(len(set(a)-set(b)))
        checks[where]=dict(heads=len(events),max_gradient=max(grad),changed=changed,pool=len(audit))
    write(out/'anchor_review.jsonl',review)
    # Independent recomputation using real suffix bytes and the time of each cited attempt.
    panel=rows(root/'prep01/plan.jsonl');texts={t['hash']:t for t in rows(root/'prep01/texts.jsonl')}
    controls=Counter();correct=Counter();loss=Counter();stat=Counter();facts=Counter()
    labels={t['i']:t for t in rows(root/'tally01/base.jsonl')}
    for item in panel:
        i=item['i'];t=dev[i-1];gold=labels[i]
        get=lambda k:texts[item['actions'][k]]['content']
        now,old=card(t['public'])
        assert get('original')==t['text']
        for k,j in item['cuts'].items():
            controls[k]+=get(k)!=t['text']
            correct[k]+=int(0<gold['h']<=j<gold['m'])
            loss[k]+=int(j>=gold['m'])
            assert get(k).endswith(''.join(t['c'][j:]))
        if get('neutral')!=get('early'):
            assert get('neutral').split('\n',1)[1]==get('early').split('\n',1)[1]
            stat['paired_change']+=1
        if item['time']:stat['time']+=1
        if not item['old_check']['ok']:stat['old_filter']+=1
        if item['time'] and not item['old_check']['ok']:stat['both']+=1
        if item['cuts']['early']>0:
            lead=get('early').splitlines()[0]
            if '没有答对' in lead:facts['previously_incorrect']+=1
            elif '答对了' in lead:facts['previously_correct']+=1
            else:facts['no_evidence']+=1
    v=dict(checks=checks,style=drift(root),panel=dict(size=len(panel),changed=controls,correct=correct,lost=loss,stat=stat,facts=facts),api=0,
        sources={str(f):digest(f) for f in [Path(__file__),root/'prep01/manifest.json',root/'tally01/metrics.json',out/'anchor_review.jsonl']})
    print(checks,v['panel']);print(v['style']['early'])
    dump(out/'verified.json',v)
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
