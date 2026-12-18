"""Audit choices independently and describe how existing Content scores track math."""
from .extend import BASE,read,load,verify,save,sha,ARMS,BRIDGE
from pathlib import Path
from collections import Counter
import sys
import numpy as np

def run(out,src):
    out.mkdir()
    assert verify(src)['input']==sha(BASE/'transfer_freeze01/done.json')
    rows=read(src/'review.jsonl')
    result=load(src/'results.json')
    labels={r['i']:r for r in load(BRIDGE/'final_math01/labels.json')}
    setting={'old':('oldjoint314','oldsft314'),'hint':ARMS[:2],'blank':ARMS[2:]}
    scores={}
    for folder in ('encode01','transfer01'):
        part=BASE/folder/'dev'
        verify(part)
        for z,t in zip(read(part/'input.jsonl'),read(part/'rows.jsonl'),strict=True):
            if z['image'] or (folder=='encode01' and z['i'] not in (2,3)):continue
            a=setting['old'][z['i']-2] if folder=='encode01' else ARMS[z['i']]
            assert t['indices'][-1]+1==len(t['tokens']) and t['tokens'][-1]==198
            assert z['digest']==labels[z['j']]['arms'][a]['hash']
            scores[z['j'],a]=t['logits'][-1]
    assert len(scores)==516
    checks={}
    for m,arms in setting.items():
        sample=[z for z in rows if z['mode']==m]
        assert len(sample)==140 and len({r['id'] for r in sample})==140
        paired=read(src/(m+'.jsonl')) if m!='blank' else []
        def grade(z):
            if z is None:return [1.,5.]
            v=sum(z[k+'_score'] for k in ('history','strategy','coherence','comprehension'))/4
            return [v,v]
        summary=[];gains=[];y=[];ids=[];changes=Counter()
        for j,z in enumerate(sample):
            assert z['j']==j
            if j in labels:
                l,r=[scores[j,a] for a in arms]
                tags=[labels[j]['arms'][a]['label'] for a in arms]
                assert tags==z['tags']
                idx=int(r>l)
                changes[tags[0]+'→'+tags[idx]]+=1
                if set(tags)=={'P','E'}:
                    y.append(.5 if l==r else float(tags[idx]=='P'))
                    ids.append(z['qid'])
                    if paired:
                        good,bad=[paired[j]['scores'][arms[tags.index(t)]] for t in ('P','E')]
                        pg,pe=map(grade,[good,bad])
                        gains.append([pg[0]-pe[1],pg[1]-pe[0]])
            else:idx=0
            assert idx==z['choice']['last']
            if paired:
                p=paired[j]
                assert p['id']==z['id'] and p['source']['last']==arms[idx]
                summary.append(grade(p['scores'][arms[idx]]))
        assert len(y)==result['math'][m]['last']['n'] and sum(y)==result['math'][m]['last']['hits']
        checks[m]=dict(transitions=dict(changes),q=ids,correct=y)
        if paired:
            assert np.allclose(np.mean(summary,axis=0),result['content'][m]['last']['bounds'])
            exact=[r[0] for r in gains if r[0]==r[1]]
            checks[m].update(P_minus_E=np.mean(gains,axis=0).tolist(),valid=len(exact),
                         wtl=[sum(np.sign(d)==i for d in exact).item() for i in (1,0,-1)])
    q=checks['hint']['q']+checks['blank']['q']
    y=checks['hint']['correct']+checks['blank']['correct']
    u=sorted(set(q));groups={a:[b for a0,b in zip(q,y) if a0==a] for a in u}
    w=np.random.default_rng(42).multinomial(len(u),[1/len(u)]*len(u),size=10000)
    ci=np.quantile((w@[sum(groups[k]) for k in u])/(w@[len(groups[k]) for k in u]),[.025,.975])
    assert np.allclose(result['math']['transfer']['last']['ci'],ci)
    save(out/'audit.json',dict(code=sha(Path(__file__)),source=sha(src/'done.json'),checks=checks,ci=ci.tolist(),api=0))
    print('ok',len(y),sum(y),ci)
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],BASE/sys.argv[2])
