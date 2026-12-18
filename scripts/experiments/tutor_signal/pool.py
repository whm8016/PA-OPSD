"""Quantify what an oracle selector could and could not recover. Post-hoc only."""
import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from .score import rows,load,dump,digest,write,D,boot
from .active import hazard,covariates,screened,V
from .transfer import S,G,question,ends
ARMS=['base','scale','cal','both','ce','fixed','live']
def run(out):
    out.mkdir()
    root=out.parent
    sources=[root/'compare01/results.json',root/'check01/results.json']
    for f,k in zip(sources,['inputs','hashes']):
        for path,h in load(f)[k].items():assert digest(Path(path))==h
    for folder in ('transfer01','active01'):
        for path,h in load(root/folder/'lock.json').items():assert digest(Path(path))==h
    src=[D/'check_full03/generated',S/'check_full/generated']
    drafts={}
    for loc in src:
        for arm,h in load(loc/'done.json').items():
            f=loc/(arm+'.jsonl');assert digest(f)==h
            new=rows(f)
            if arm in drafts:assert drafts[arm]==new
            drafts[arm]=new
    assert sorted(drafts)==sorted(ARMS)
    aux=[rows(f/'math02/records.jsonl' if f==S else f/'math01/records.jsonl') for f in (S,D)]
    labels={(x['j'],x['arm']):x for u in aux for x in u}
    gold=rows(G.parent/'panel01/inputs/dev.jsonl')
    frozen={(r['i'],r['arm']):r for r in rows(root/'transfer01/pred.jsonl')}
    first=rows(root/'compare01/records.jsonl')
    masks={r['i']:r for r in first}
    base=rows(root/'score01/records.jsonl')
    rich=[k for k in next(iter(frozen.values()))['scores'] if k.startswith(('live_','frozen_','random_','long_','all_'))]
    tr=screened(V/'pack02','train')
    vec=DictVectorizer().fit([z for v in tr for z in covariates(v,'rich')])
    assert vec.get_feature_names_out().tolist()==load(root/'active01/rich.json')
    h1=np.load(root/'active01/heads.npz');h2=np.load(root/'transfer01/heads.npz')
    w={k:[h1[k],h2[k+'_p'],h2[k+'_d']] for k in rich}
    records=[];dup=0
    for b in base:
        i=b['i'];u=gold[i-1];q,stem=question(u)
        assert b['q']==q and 'image_' not in stem
        rec={};seen={}
        for arm in ARMS:
            r=drafts[arm][i-1]
            assert u['id']==r['id'] and all(r[k]==drafts['base'][i-1][k] for k in ('id','prediction','prompt'))
            ann=labels[i,arm]
            text=r['content']
            expected=masks[i]['arms'][arm] if arm in ('scale','cal') else b['outcome'][arm]
            assert ann['q']==q and expected['tag']==ann['tag']
            if text in seen:
                dup+=1
                assert seen[text]==ann['tag']
            seen[text]=ann['tag']
            mat=vec.transform(covariates(dict(t=text,ends=ends(text),stem=stem),'rich'))
            scores={}
            for k in rich:
                e,p,d=[hazard(mat@c-2.)['none'] for c in w[k]]
                score=e*(1-p)*d
                if (i,arm) in frozen:assert abs(score-frozen[i,arm]['scores'][k]['rank'])<1e-12
                scores.setdefault(k.split('_')[0],[]).append(score)
            rec[arm]=dict(text=text,tag=ann['tag'],why=ann['reason'],outside=ann['unknown_id'],correct=ann['correct_only'],tokens=len(r['tokens']),
                scores={k:float(np.mean(z)) for k,z in scores.items()})
        allowed=[k for k in ARMS if rec[k]['outside']<=rec['base']['outside'] and rec[k]['correct']>=rec['base']['correct']]
        choices={}
        for suffix,pool in [('',ARMS),('_guard',allowed)]:
            for m in rec['base']['scores']:
                choices['pick_'+m+suffix]=max(pool,key=lambda k:rec[k]['scores'][m])
            choices['short'+suffix]=min(pool,key=lambda k:len(rec[k]['text']))
            choices['oracle'+suffix]=max(pool,key=lambda k:rec[k]['tag']=='P')
        records.append(dict(i=i,q=q,public=u['public'][1]['content'],e=b['e'],ends=b['ends'],suspect=b['pred']['live'],queue=i in load(root/'score01/results.json')['scores']['live']['top'],
                            candidates=rec,choice=choices))
    assert len(records)==86
    summary={}
    for name in [*ARMS,*records[0]['choice']]:
        a=[r['candidates'][name if name in ARMS else r['choice'][name]] for r in records]
        delta=[int(t['tag']=='P')-int(r['candidates']['base']['tag']=='P') for t,r in zip(a,records)]
        summary[name]=dict(useful=sum(t['tag']=='P' for t in a),error=sum(t['tag'][0]=='E' for t in a),
            unknown=sum(t['tag'][0]=='U' for t in a),outside=sum(t['outside'] for t in a),correct=sum(t['correct'] for t in a),
            up=delta.count(1),down=delta.count(-1),effect=boot([r['q'] for r in records],delta))
    print('duplicates',dup)
    for k,y in summary.items():print(k,*list(y.values())[:7])
    # Prefix the seven-way selection policies so the live generator is unambiguous.
    write(out/'panel.jsonl',records)
    dump(out/'results.json',dict(summary=summary,duplicates=dup,hashes={str(f):digest(f) for f in
        [*sources,Path(__file__),D/'math01/records.jsonl',S/'math02/records.jsonl',out/'panel.jsonl',*(s/'done.json' for s in src)]}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
