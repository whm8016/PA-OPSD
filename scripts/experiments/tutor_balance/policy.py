"""Weights use the less favorable transfer across the two error families."""
from .influence import questions

def rank_weights(ts,cos):
    assert len(ts)==8
    scores=[]
    for i,t in enumerate(ts):
        means={}
        for k in 'HM':
            v=[cos[i][j] for j,u in enumerate(ts) if u['kind']==k and not questions(t)&questions(u)]
            assert v
            means[k]=sum(v)/len(v)
        scores.append(dict(**means,worst=min(means.values())))
    weights=[0.0]*len(ts);rotated=weights.copy()
    for k in 'HM':
        ind=[j for j,t in enumerate(ts) if t['kind']==k]
        assert len(ind)==4
        for rank,j in enumerate(sorted(ind,key=lambda j:(scores[j]['worst'],ts[j]['i'])),1):
            weights[j]=rank/20
        for r,j in enumerate(ind):rotated[j]=weights[ind[r-1]]
    return weights,rotated,scores

def refresh(ts,generated,feedback):
    revised=[];events=[]
    for t,v in zip(ts,generated,strict=True):
        assert t['id']==v['id'] and t['prompt']==v['prompt'] and t['prediction']==v['prediction']
        label=feedback[t['i']]
        flags=dict(same_old=v['first']==t['refs'][0],new=v['content'] not in t['texts'],
          observed=label is not None,complete=len(v['tokens'])<192 and v['tokens'][-1] in (151643,151645),
          same_error=bool(label and label[t['kind']] and sum(label[k] for k in 'HMDU')==1))
        use=all(flags.values())
        if use:
            k=next(j for j,(x,y) in enumerate(zip(t['chosen'],v['tokens'])) if x!=y)
            t=dict(t,prefix=k,rejected=v['tokens'],texts=[t['texts'][0],v['content']],review=[t['review'][0],label],
                   src=[t['src'][0],'current'])
        events.append(dict(i=t['i'],use=use,**flags))
        revised.append(t)
    return revised,events
