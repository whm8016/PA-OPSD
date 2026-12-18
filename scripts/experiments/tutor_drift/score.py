"""Paired, out-of-fold only. No external dev or test data."""
from pathlib import Path
import numpy as np
from ..tutor_handoff.pack import rows,dump,digest,load,write
from ..tutor_replay.joint_eval import paired
import sys

def measures(m,ref,top,edits):
    a,b,c=m
    u,w,v=np.subtract(m,ref)
    return dict(low=float(w-max(u,v)),against_original=float(w-u),against_wording=float(w-v),
                bias=float(abs(u-v)),joint=int(b>max(a,c)),original=int(b>a),wording=int(b>c),
                first=int(edits[1][0]==top),fix_ll=b,correct_delta=float(w))

def run(root,out,source):
    out.mkdir()
    src=root/source
    meta=load(src/'done.json')
    assert not meta['short']
    for name,h in meta['files'].items():assert digest(src/name)==h
    assert all(digest(Path(k))==v for k,v in meta['hashes'].items())
    data=rows(root.parent/'tutor_replay_20261216_r1/input01/train.jsonl')
    arms=['drift','hold','shuffle','switch','reverse','both','ce','live','fixed']
    seeds=[1216,42,314,2718,2026]
    led=[];moves=[];train=[]
    for fold in range(5):
        d=src/f'fold{fold}'
        panel=load(d/'index.json')
        for seed in seeds:
            base=load(d/f'{seed}_fixed.json')
            for name in arms+['base']:
                r=load(d/f'{seed}_{name}.json') if name!='base' else base
                last=r['epochs'][-1]
                a=last['held'] if name!='base' else r['probe']
                assert r['probe']==base['probe']
                for i,j in enumerate(panel['held']):
                    x=data[j]
                    led.append(dict(fold=fold,j=j,q=x['q'],seed=seed,arm=name,**measures(a['mean'][i],r['probe']['mean'][i],a['top'][i],x['edits'])))
                for i,j in enumerate(panel['train']):
                    x=data[j]
                    a=last['train'] if name!='base' else r['init']
                    train.append(dict(fold=fold,j=j,q=x['q'],seed=seed,arm=name,**measures(a['mean'][i],r['init']['mean'][i],a['top'][i],x['edits'])))
                if last['neg'] is None or name=='base':continue
                for e,u in enumerate(r['epochs']):
                    neg=u['neg']
                    if name=='drift' and e:
                        expected=[0 if a[0]-b[0]>=a[2]-b[2] else 2 for a,b in zip(u['before'],r['init']['mean'])]
                        assert expected==neg
                    moves.append(dict(fold=fold,seed=seed,epoch=e+1,arm=name,n=len(neg),wording=neg.count(2),
                      changed=sum(x!=y for x,y in zip(neg,base['epochs'][e]['neg'])),
                      switched=sum(x!=y for x,y in zip(neg,r['epochs'][max(e-1,0)]['neg']))))
    write(out/'held.jsonl',led);write(out/'moves.jsonl',moves);write(out/'training.jsonl',train)
    keys=list(measures([0,0,0],[0,0,0],0,[[1],[1],[1]]))
    table={};values={};inside={};paths={}
    for name in arms+['base']:
        values[name]={};table[name]={};inside[name]={}
        for key in keys:
            vals=[]
            for s in seeds:
                sub=sorted([x for x in led if x['seed']==s and x['arm']==name],key=lambda x:x['j'])
                assert [x['j'] for x in sub]==list(range(43))
                vals.append([x[key] for x in sub])
            v=np.array(vals)
            table[name][key]=dict(avg=float(v.mean()),seeds=v.mean(1).tolist(),main_sum=float(v[0].sum()))
            values[name][key]=v.mean(0)
            inside[name][key]=float(np.mean([x[key] for x in train if x['arm']==name]))
        paths[name]=[{k:sum(x[k] for x in moves if x['arm']==name and x['epoch']==e) for k in ['n','wording','changed','switched']} for e in [1,2,3]]
        print(name,*[round(table[name][k]['avg'],4) for k in ['low','bias','joint','wording','first']],round(inside[name]['low'],4),paths[name][-1]['switched'])
    pairs={name:{k:paired([x['q'] for x in data],values['drift'][k]-values[name][k]) for k in keys} for name in arms[1:]+['base']}
    dump(out/'metrics.json',dict(source=digest(src/'done.json'),entry=digest(Path(__file__)),held=table,train=inside,paired=pairs,paths=paths))
    print(pairs['both']['low'])
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2],sys.argv[3])
