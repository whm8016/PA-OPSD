"""Evaluate the precomputed same-student policy on new drafts with existing blind annotations."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from .score import D,boot,load,rows,dump,digest,write,ROOT
from ..tutor_replay.math_panel import parse
S=ROOT/'tutor_spill_20261216_r1'
def run(out):
    out.mkdir()
    tr=out.parent/'transfer01'
    panel=S/'panel02'
    for key in ('blind.jsonl','members.jsonl','groups.json','summary.json'):
        assert digest(panel/key)==digest(S/'panel01'/key)
    labels=S/'labels01/review.txt'
    for f in (tr/'lock.json',panel/'lock.json'):
        for p,h in load(f).items():assert digest(Path(p))==h
    pred=rows(tr/'pred.jsonl')
    gen=S/'check_full/generated'
    sets={k:rows(gen/(k+'.jsonl')) for k in ('cal','scale','base')}
    for k,v in sets.items():assert digest(gen/(k+'.jsonl'))==load(gen/'done.json')[k]
    blind={x['idx']:x for x in rows(panel/'blind.jsonl')}
    members={(x['j'],x['arm']):x for x in rows(panel/'members.jsonl')}
    tags=parse(labels,blind)
    base={r['j']:r for r in rows(D/'math01/records.jsonl') if r['arm']=='base'}
    source={r['idx']:r for r in rows(D/'panel01/blind.jsonl')}
    data={};same=[];changed=[]
    for r in pred:
        i=r['i'];k=r['arm'];s=sets[k][i-1]
        ref=members[i,k]
        assert s['id']==ref['jid'] and r['q']==ref['q'] and len(s['content'])==r['length']
        if k=='base':
            y=base[i]
            assert source[y['idx']]['text']==s['content']
            tag,why=y['tag'],y['reason']
        else:
            assert blind[ref['idx']]['text']==s['content'] and blind[ref['idx']]['j']==i
            tag,why=tags[ref['idx']]
            if s['content']==sets['base'][i-1]['content']:
                same.append([i,k])
                if tag!=base[i]['tag']:
                    changed.append([i,k,tag,base[i]['tag']])
        weights={}
        for method in ('live','frozen','random','length','long','all'):
            scores=[u for b,u in r['scores'].items() if b.split('_')[0]==method]
            assert len(scores)==(1 if method=='all' else 5)
            for mode in ('rank','noerror'):
                weights[method+'_'+mode]=float(np.mean([u[mode] for u in scores]))
        weights['short']=-r['length']
        data.setdefault(i,{})[k]=dict(tag=tag,why=why,q=r['q'],outside=ref['unknown'],text=s['content'],scores=weights)
    assert len(data)==86
    pair={};details=[]
    for n,arms in [(2,['scale','cal']),(3,['base','scale','cal']),(4,['base','scale','cal'])]:
        choices={};metrics={};ok={}
        for m in [*arms,*data[next(iter(data))]['base']['scores']]:
            ids=[];usable=[];errors=[];unknown=[];outside=[]
            for j,row in data.items():
                k=m if m in arms else max(arms,key=lambda a:row[a]['scores'][m])
                ids.append(k)
                t=row[k]
                tag=row['base']['tag'] if n==3 and t['text']==row['base']['text'] else t['tag']
                usable.append(int(tag=='P'));errors.append(int(tag[0]=='E'))
                unknown.append(int(tag[0]=='U'));outside.append(t['outside'])
            ok[m]=np.array(usable)
            choices[m]=ids
            metrics[m]=dict(useful=sum(usable),error=sum(errors),unknown=sum(unknown),outside=sum(outside),picks=dict(Counter(ids)))
        q=[u['base']['q'] for u in data.values()]
        diff=np.ptp([ok[a] for a in arms],axis=0)>0
        for m,v in metrics.items():
            v['discordant_wins']=int(ok[m][diff].sum())
            v['live_minus']=boot(q,ok['live_rank']-ok[m])
            v['live_up']=int(sum(ok['live_rank']>ok[m]))
            v['live_down']=int(sum(ok['live_rank']<ok[m]))
        key={2:'pair',3:'with_parent',4:'raw_parent'}[n]
        pair[key]=dict(metrics=metrics,choice=choices,discordant=int(diff.sum()),ceiling=int(np.max([ok[x] for x in arms],axis=0).sum()))
        if n!=4:
            print(key,diff.sum(),pair[key]['ceiling'])
            for m,v in metrics.items():
                if m.endswith('_noerror') and m!='live_noerror':continue
                print(m,*(v[k] for k in ['useful','error','unknown','outside','discordant_wins','live_up','live_down']))
    for t,(i,r) in enumerate(data.items()):
        details.append(dict(i=i,arms=r,pair={k:v[t] for k,v in pair['pair']['choice'].items()},three={k:v[t] for k,v in pair['with_parent']['choice'].items()}))
    write(out/'records.jsonl',details)
    print('same',len(same),'disagree',changed)
    dump(out/'results.json',dict(groups=pair,same=same,disagree=changed,inputs={str(f):digest(f) for f in [tr/'lock.json',panel/'lock.json',labels,Path(__file__),out/'records.jsonl',D/'math01/records.jsonl',D/'panel01/blind.jsonl']}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
