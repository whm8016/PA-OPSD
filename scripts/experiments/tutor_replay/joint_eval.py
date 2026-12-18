"""Trace fixed-prefix likelihood into real free generation, with locked inputs."""
from pathlib import Path
import sys,re,json,hashlib
from collections import Counter
from statistics import mean
import numpy as np
from ..tutor_handoff.pack import G,dump,digest,load,rows,write
from ..tutor_patch.prepare import H
from ..tutor_handoff.evaluate import interval
from .report import metric

ARMS=('base','ce','fixed','live')
def diverge(seq,new):
    return next((k for k,(a,b) in enumerate(zip(seq,new)) if a!=b),min(len(seq),len(new)))

def exposure(row,original,new,top):
    p=row['prefix']
    first=tuple(y[0] for y in row['edits'])
    assert original[:len(p)]==p and original[len(p)]==first[0]
    k=diverge(original,new)
    n=len(p)
    if k<n:
        where='ended' if len(new)<=k or new[k] in (151643,151645) else 'earlier'
    elif k==n:
        where='ended' if len(new)<=k or new[k] in (151643,151645) else 'at'
    else:
        where='same_first'
    actual=None if k<n or len(new)<=n else new[n]
    return dict(offset=n,first=first,top=top,observed=actual,common=k,where=where,
                reaches=int(actual is not None),greedy_match=None if actual is None else int(actual==top),
                exact_fix=int(actual==first[1]),same_full=int(original==new),distance=k-n,
                whole_fix=int(new[:n+len(row['edits'][1])]==p+row['edits'][1]))

def paired(q,vals):
    labels,ids=np.unique(q,return_inverse=True)
    sample=np.random.default_rng(1216).integers(len(labels),size=(10000,len(labels)))
    v=np.array(vals,dtype=float)
    assert len(v)==len(q)
    means=np.bincount(ids,weights=v)[sample].sum(axis=1)/np.bincount(ids)[sample].sum(axis=1)
    return dict(n=len(v),q=len(labels),mean=float(v.mean()),ci=np.quantile(means,[.025,.975]).tolist(),
                positive=int((v>0).sum()),tie=int((v==0).sum()),negative=int((v<0).sum()))

def card(info,r):
    raw=info['public'][1]['content'];q=raw.splitlines()[1][1:-1]
    notes=json.loads(raw.split('\n学情记录\n')[-1].split('\n预测诊断')[0])['可引用历史']
    seen={z.splitlines()[0][1:-1] for z in notes}
    correct={z.splitlines()[0][1:-1] for z in notes if z.endswith('结果: 正确')}
    cited=set(re.findall(r'\[(\d+)\]',r['content']))-{q}
    return dict(q=q,jid=r['id'],history_count=len(seen),has_correct=int(bool(correct)),
                cap=int(len(r['tokens'])==192),n_tokens=len(r['tokens']),length=len(r['content']),
                empty=int(not r['content']),cites=int(bool(cited)),unknown=int(bool(cited-seen)),
                correct_only=int(bool(cited) and cited<=correct),
                end_question=int(r['content'].rstrip().endswith(('？','?'))),
                unfinished=int(bool(r['content']) and not r['content'].rstrip().endswith(tuple('。？!！?….”）)~'))))

def public(root,d):
    info=rows(G.parent/'panel01/inputs/dev.jsonl')
    old=rows(G/'generate/responses.jsonl')
    pred={k:rows(d/'generated'/(k+'.jsonl')) for k in ARMS}
    n=len(pred['base'])
    assert pred['base']==old[:n]
    assert digest(root/'7B核验约定.md')
    for name,gen in pred.items():
        assert len(gen)==n
        assert digest(d/'generated'/(name+'.jsonl'))==load(d/'generated/done.json')[name]
        for z,x,y in zip(gen,info[:n],old[:n],strict=True):
            assert z['id']==x['id']==y['id'] and z['prompt']==y['prompt'] and len(z['tokens'])<=192
    return pred,info[:n]

def run(root,name,out):
    out.mkdir()
    d=root/name
    pred,info=public(root,d)
    n=len(info);small=n==4
    assert small or n==140
    local=rows(root/'input01/dev.jsonl')[:4 if small else 38]
    ix={x['j']:i for i,x in enumerate(local)}
    data={}
    for arm in ['live','fixed','ce','both','wording','original','sham_ce','sham_live']:
        key='1216_'+arm if not arm.startswith('sham') else 'sham/1216_'+arm.split('_')[1]
        rec=load(d/(key+'.json'))
        data[arm]=rec['epochs'][-1]['dev']
        if 'base' in data:assert data['base']==rec['dev0']
        data['base']=rec['dev0']
    comp=[];summ={};pairs={}
    for arm,v in data.items():
        r=[]
        for i,x in enumerate(local):
            m=metric(x,{k:a[i] for k,a in v.items()})
            row=dict(j=x['j'],q=x['q'],arm=arm,top=v['top'][i],scores=v['mean'][i],**m)
            r.append(row);comp.append(row)
        summ[arm]={k:sum(x[k] for x in r) for k in ['vs_word','vs_orig','both','first','repeat','unique']}
        summ[arm]['unique_first']=sum(x['first'] for x in r if x['unique'])
        summ[arm]['mean_gap']=mean(x['gap'] for x in r)
        summ[arm]['mean_ll']=mean(x['fix_ll'] for x in r)
    for arm,ctrl in [('live','fixed'),('live','base'),('ce','base'),('live','ce'),('live','sham_live'),('ce','sham_ce'),('live','both')]:
        left,right=[[x for x in comp if x['arm']==k] for k in [arm,ctrl]]
        pairs[arm+'-'+ctrl]={k:paired([x['q'] for x in left],[a[k]-b[k] for a,b in zip(left,right)]) for k in ['vs_word','vs_orig','both','first','gap','fix_ll']}
    write(out/'local.jsonl',comp)
    dump(out/'local.json',dict(table=summ,paired=pairs,rounding=load(d/'probe.rounding.json')))
    members=[];obs=[];public_stats={};actual={}
    for arm,arr in pred.items():
        for j,x in enumerate(arr,1):
            orig=pred['base'][j-1]
            members.append(dict(j=j,arm=arm,unchanged=int(orig['tokens']==x['tokens']),same_text=int(orig['content']==x['content']),
                     common=diverge(orig['tokens'],x['tokens']),**card(info[j-1],x)))
            if j in ix:
                i=ix[j];e=exposure(local[i],orig['tokens'],x['tokens'],data[arm]['top'][i])
                obs.append(dict(j=j,arm=arm,q=local[i]['q'],**e))
        records=[t for t in members if t['arm']==arm]
        pp=[u for u in obs if u['arm']==arm]
        public_stats[arm]={key:sum(x[key] for x in records) for key in list(records[0]) if key not in ['arm','jid','j','q']}
        eligible=[u for u in pp if u['first'][1] not in (u['first'][0],u['first'][2])]
        actual[arm]=dict(n=len(pp),paths=dict(Counter(x['where'] for x in pp)),matches=sum(x['greedy_match'] or 0 for x in pp),reached=sum(x['reaches'] for x in pp),
                         entry=sum(x['exact_fix'] for x in pp),whole=sum(x['whole_fix'] for x in pp),unique_n=len(eligible),
                         unique_first=sum(x['exact_fix'] for x in eligible),same=sum(x['same_full'] for x in pp))
    write(out/'members.jsonl',members);write(out/'exposure.jsonl',obs)
    dump(out/'public.json',dict(full=public_stats,old_errors=actual,changed_vs_live={k:sum(x['content']!=y['content'] for x,y in zip(pred[k],pred['live'])) for k in ARMS}))
    blind=rows(d/'offline/blind.jsonl')
    qids=[j for j,x in enumerate(info,1) if 'image_' not in x['public'][1]['content'].split('\n学情记录')[0]]
    assert small or len(qids)==86
    selected=[x for x in blind if x['j'] in qids]
    write(out/'blind.jsonl',selected)
    groups={}
    for x in selected:
        g=groups.setdefault(x['question'],[])
        g.append(x['idx'])
    assert small or len(groups)==63
    assert all(i['text']==blind[i['idx']]['text'] for i in selected)
    dump(out/'groups.json',list(groups.values()))
    dump(out/'lock.json',{str(f):digest(f) for f in [d/'receipt.json',d/'offline/mapping.json',d/'offline/blind.jsonl',out/'blind.jsonl',out/'groups.json',
                          root/'input01/dev.jsonl',root/'7B核验约定.md',Path(__file__)]})
    print(n,len(qids),len(selected),len(groups),flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,sys.argv[3],root/sys.argv[2])
