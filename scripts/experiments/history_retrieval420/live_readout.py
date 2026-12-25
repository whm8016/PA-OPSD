"""Offline, bracket-only citation audit of generated answers. Does not score Content."""
from .live_gpu import ROOT,read,rows,dump,sha
from .live import fields
from .cardpool import lines
from ..study_cards.harness.learn import mentioned
from collections import Counter
from pathlib import Path
import json,sys

def audit(out,arms):
    raw=rows(ROOT/'score01/dev420.jsonl')
    ref={r['id']:r for r in raw}
    stats={};paired={};files={}
    for arm in arms:
        zero=arm in ('mix','reverse')
        tag='train03' if arm=='full' else 'train02'
        d=ROOT/(f'zero01_{arm}_140' if zero else f'{tag}_{arm}_formal')
        assert read(d/'verified.json').get('dev',140)==140
        a=d/('result/answers.jsonl' if zero else 'result/generate/responses.jsonl')
        p=ROOT/('fit420a/dev_'+arm+'.jsonl' if zero else 'pack02/'+arm+'/dev.jsonl')
        files[arm]={str(t):sha(t) for t in (a,p)}
        obs=Counter();res=[]
        for r,x in zip(rows(p),rows(a),strict=True):
            k=r['id']
            assert k==x['id'] and r['prediction']==x['prediction']
            c=ref[k]
            card=json.loads(r['public'][1]['content'].split('学情记录\n')[1].splitlines()[0])
            hist=card['可引用历史']
            q=[fields(h)['qid'] for h in hist]
            assert q==c['choices'][arm]
            y=set(c['prior'])
            t=x['text' if zero else 'content']
            z=mentioned(t)-{fields(c['current'])['qid']}
            on=z&set(q)
            wrong={i for i in on if all(fields(h)['result']=='错误' for h in hist if fields(h)['qid']==i)}
            ok=bool(y&on)
            obs.update(n=1,eligible=bool(y),any_cite=bool(z),in_card=bool(on),outside=bool(z-set(q)),gold=ok,
                       visible=bool(y&set(q)),wrong_only=bool(wrong),multiple=len(q)>1,first=bool(len(q)>1 and q[0] in z),
                       empty=not t.strip(),cap=len(x['tokens'])==192,tokens=len(x['tokens']))
            res.append(dict(id=k,i=c['i'],arm=arm,prior=c['prior'],card=q,text=t,cited=sorted(z),matched=ok,
                            wrong_only=sorted(wrong),outside=sorted(z-set(q)),record=hist))
        assert obs['n']==140 and obs['eligible']==72
        stats[arm]=obs
        paired[arm]=res
        lines(out/(arm+'.jsonl'),res)
    delta={}
    if 'mix' in paired and 'reverse' in paired:
        for a,b in zip(paired['mix'],paired['reverse'],strict=True):
            assert a['id']==b['id'] and a['record']==b['record'][::-1]
        multi=[(a,b) for a,b in zip(paired['mix'],paired['reverse']) if len(a['card'])>1]
        delta=dict(multi=len(multi),changed=sum(a['cited']!=b['cited'] for a,b in multi),
                   follows_first=sum(a['cited']==a['card'][:1] and b['cited']==b['card'][:1] for a,b in multi),
                   lost=sum(a['matched'] and not b['matched'] for a,b in multi),
                   gained=sum(b['matched'] and not a['matched'] for a,b in multi))
    dump(out/'config.json',dict(files=files,code=sha(Path(__file__)),api=0))
    dump(out/'summary.json',dict(stats=stats,delta=delta))
    print(stats,delta)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2:])
