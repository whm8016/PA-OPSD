"""Inspect the actual state changes and all gradients, without treating unknown as resolved."""
from .audit import *
from collections import Counter
def run(o,stage):
    b=o.parent;o.mkdir();d=b/stage/'result'
    assert read(b/('audit_'+stage)/'passed.json')['passed']
    train=rows(b/(stage+'_in')/'train.jsonl')
    arms=read(d/'done.json')['arms']
    assert arms==['live','static','pool','ce']
    obs=rows(d/'feedback.jsonl');grad=rows(d/'grad.jsonl')
    if (d/'fork.json').exists():
        obs.extend([dict(t,tag='static') for t in obs if t['tag']=='live' and t['rnd']==1])
        grad.extend([dict(t,tag='static') for t in grad if t['tag']=='live' and t['step']<=2])
    by={(t['tag'],t['rnd']):t for t in obs}
    results={}
    for arm in arms:
        totals=[];tracks={}
        for j,name in enumerate(['base_round1',arm+'_round2',arm+'_round3',arm+'_train'],1):
            gen=rows(d/(name+'.jsonl'))
            counts=Counter()
            for t,v in zip(train,gen,strict=True):
                i=t['i'];key=str(i);state=replay_state(t,v)
                assert v['id']==t['id']
                if j<4:
                    assert by[arm,j]['observed'][key]==state
                    weight=by[arm,j]['weights'][key]
                else:weight=None
                counts[state]+=1
                tracks.setdefault(i,[]).append(state)
                add(o/'paths.jsonl',dict(i=i,arm=arm,round=j,weight=weight,state=state,text=v['content'],final=(j==4)))
            totals.append(dict(counts))
        events=[]
        for j in range(2,4):
            changed=[t['i'] for t in train if by[arm,j]['observed'][str(t['i'])]!=by[arm,j-1]['observed'][str(t['i'])]]
            lost=[i for i in changed if tracks[i][j-2]=='known_good']
            events.append(dict(rnd=j,changed=changed,lost=lost,relative_weight_change=sum(abs(v-by[arm,1]['weights'][i]) for i,v in by[arm,j]['weights'].items())/16))
        a=[x for x in grad if x['tag']==arm]
        assert len(a)==24
        gsum=[sum(sum(x['grad'][k]) for x in a) for k in range(3)]
        assert gsum[0]>0 and ((arm=='ce')==(sum(gsum[1:])==0))
        effective={i:sum(4*x['scale'] for x in a if x['i']==i) for i in tracks}
        assert abs(sum(effective.values())-24)<1e-5
        results[arm]=dict(counts=totals,tracks=tracks,events=events,scale=effective,direct_gradient_sum=gsum)
        print(arm,totals,events)
    assert results['static']['scale']==results['pool']['scale']
    write(o/'results.json',results)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
