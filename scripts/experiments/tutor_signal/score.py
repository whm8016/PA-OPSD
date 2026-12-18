"""Score locked sentence priorities. No labels are used to set queue positions."""
from pathlib import Path
import sys
import numpy as np
from ..tutor_handoff.pack import load,rows,dump,write,digest,salt,ROOT
D=ROOT/'tutor_drift_20261216_r2'
V=ROOT/'tutor_handoff_20261216_r1'
Z=ROOT/'tutor_patch_20261216_r1'
ARMS=('base','live','fixed','ce','both')

def boot(q,x):
    keys=sorted(set(q))
    r=np.random.default_rng(1216)
    a=r.integers(len(keys),size=(10000,len(keys)))
    totals=np.array([sum(y for k,y in zip(q,x) if k==j) for j in keys])
    counts=np.array([q.count(j) for j in keys])
    ratio=totals[a].sum(1)/counts[a].sum(1)
    return [float(np.mean(x)),*np.quantile(ratio,[.025,.975]).tolist()]

def queue(ids,s):
    return sorted(range(len(ids)),key=lambda j:(-s[j],salt(1216,ids[j])))[:20]

def evaluate(ids,labels,locs,risks):
    p=np.array(locs)
    y=labels>0
    ok=(p==labels)&y
    idx=queue(ids,risks)
    cmp=np.subtract.outer(np.array(risks)[y],np.array(risks)[~y])
    return dict(hit=int(ok.sum()),top=[ids[j] for j in idx],error20=int(y[idx].sum()),
                exact20=int(ok[idx].sum()),auc=float(np.mean((cmp>0)+.5*(cmp==0)))),ok.astype(int)

def simulate(records,indices,arm):
    def count(key):
        return sum(r['outcome'][arm if r['i'] in indices else 'base'][key] for r in records)
    delta=[r['outcome'][arm]['useful']-r['outcome']['base']['useful'] if r['i'] in indices else 0 for r in records]
    return dict(useful=count('useful'),error=count('error'),unknown=count('unknown'),up=delta.count(1),down=delta.count(-1),
                outside=count('unknown_id'),useful_delta=boot([x['q'] for x in records],delta))

def run(out):
    out.mkdir()
    root=out.parent
    f=root/'full01/signals.jsonl'
    lock=load(f.parent/'lock.json')
    assert digest(f)==lock['pred'] and lock['tokens']==23521
    for k,h in lock['input'].items():assert digest(Path(k))==h
    fl=[V/'verify02/cases.jsonl',Z/'stable02/1216/pred.jsonl',D/'math01/records.jsonl',D/'panel01/members.jsonl',
        D/'panel01/blind.jsonl',Z/'stable_score01/results.json',Z/'prep01/plan.jsonl']
    truth={r['i']:r for r in rows(fl[0]) if r['arm']=='joint42'}
    old={r['i']:r for r in rows(fl[1]) if r['arm']=='joint42'}
    math={(r['j'],r['arm']):r for r in rows(fl[2])}
    member={(r['j'],r['arm']):r for r in rows(fl[3])}
    blind={r['idx']:r for r in rows(fl[4])}
    reference=load(fl[5])['1216']['joint42']['methods']
    assert {r['i']:r['e'] for r in rows(fl[6])}=={i:r['e'] for i,r in truth.items() if r['e']}
    data=[];null=[]
    for r in rows(f):
        i=r['i']
        if 'image_' in r['stem']:
            assert i not in truth
            continue
        t=truth[i]
        assert t['q']==r['q']==old[i]['q'] and t['t']==r['text'] and t['ends']==r['ends']
        outcome={}
        for name in ARMS:
            item=math[i,name]
            assert item['q']==r['q'] and member[i,name]['jid']==r['id'] and blind[item['idx']]['j']==i
            if name=='base':assert blind[item['idx']]['text']==t['t']
            outcome[name]={k:item[k] for k in ('tag','error','useful','unknown','unknown_id','reason','idx')}
        s=r['score']
        s['last']=list(range(1,len(t['ends'])+1))
        s['length']=np.diff([0]+t['ends']).tolist()
        for key in ('live3','fixed3','rule','all'):
            a=old[i]['pred'][key]
            s['old_'+key]=a['scores'][1:]
            assert len(s['old_'+key])==len(t['ends'])
        pred={k:int(np.argmax(v))+1 for k,v in s.items()}
        risk={k:max(v) for k,v in s.items()}
        for key in ('live3','fixed3'):
            a=old[i]['pred'][key]
            pred['abstain_'+key]=a['pos']
            risk['abstain_'+key]=a['risk']
        data.append(dict(i=i,q=t['q'],e=t['e'],ends=t['ends'],text=t['t'],stem=r['stem'],score=s,pred=pred,risk=risk,outcome=outcome))
        null.append(r['null'])
    assert len(data)==86 and len(truth)==len(old)==86
    ids=[r['i'] for r in data];e=np.array([r['e'] for r in data])
    assert sum(e>0)==38
    q=[r['q'] for r in data if r['e']]
    results={};hits={}
    for k in data[0]['pred']:
        met,h=evaluate(ids,e,[r['pred'][k] for r in data],[r['risk'][k] for r in data])
        results[k]=met;hits[k]=h
        print(k,met['hit'],met['exact20'],met['error20'],round(met['auc'],3))
    for k in ('live3','fixed3'):
        assert results['abstain_'+k]['hit']==reference[k]['hit']
        assert results['abstain_'+k]['top']==reference[k]['top20']
    compare={k:boot(q,(hits['live']-h)[e>0]) for k,h in hits.items()}
    shifts=[]
    for it in zip(*null,strict=True):
        r,_=evaluate(ids,e,[int(np.argmax(s))+1 for s in it],[max(s) for s in it])
        shifts.append(r)
    placebo={}
    for k in ('hit','exact20','error20','auc'):
        vals=[r[k] for r in shifts]
        placebo[k]=[float(np.mean(vals)),*np.quantile(vals,[.025,.975]).tolist(),sum(x>=results['live'][k] for x in vals)]
    branch={}
    for k in ('live','fixed','live_const','uncertain','old_live3','abstain_live3','length','last'):
        branch[k]={a:simulate(data,results[k]['top'],a) for a in ARMS[1:]}
    chance=sum(1/len(r['ends']) for r in data if r['e'])
    oracle={}
    for a in ARMS:
        base=simulate(data,ids,a)
        rand=43+20/86*(base['useful']-43)
        oracle[a]=dict(all=base,random_useful=rand,perfect=43+min(20,base['up']))
    assert oracle['base']['all']['useful']==43 and oracle['base']['all']['error']==40
    print('placebo',placebo,'chance',chance,'queue',branch['live']['live'],'bounds',oracle['live'])
    print('agreement',sum(r['pred']['live']==r['pred']['fixed'] for r in data),compare['fixed'])
    write(out/'records.jsonl',data)
    write(out/'shifts.jsonl',shifts)
    dump(out/'results.json',dict(scores=results,deltas=compare,shifts=placebo,switch=branch,oracle=oracle,random_hit=chance,
         hashes={str(x):digest(x) for x in [*fl,f,Path(__file__),out/'records.jsonl',out/'shifts.jsonl']}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
