"""Offline sensitivity to the earlier and current readings. Neither is treated as ground truth."""
import re,sys
from collections import Counter
from . import R,J,SRC,rows,sha,read,lines,dump

def unpack_code(k):
    a=k[0]
    assert a in 'PMUWD'
    return dict(step=a=='P' and 'D' not in k,wrong=a=='M',direct='D' in k,unclear=a=='U')

def main(place):
    home=R/place;old=J/'blind01/judgments.jsonl';source=home/'answers.jsonl';v=read(home/'stats.json')
    assert v['answers']==sha(source)
    data=rows(source)
    assert {x['i'] for x in rows(old)}=={x['i'] for x in data if not x['image']}
    ls=[]
    arms=['start','a','b']
    out=home/'reread';out.mkdir()
    for y in rows(old):
        x=data[y['i']-1]
        assert x['i']==y['i'] and x['q']==str(y['q']) and not x['image']
        for arm in arms:
            assert x[arm]['mark']
            before=y[arm]['mark'];now=x[arm]['mark']['code']
            a=unpack_code(before);b=unpack_code(now)
            ls.append(dict(i=x['i'],q=x['q'],arm=arm,old=before,new=now,was=a,is_now=b,
                       changed=a!=b,old_note=y[arm]['note'],reply=x[arm]['content'],now_mark=x[arm]['mark']))
    assert len(ls)==86*3
    lines(out/'cases.jsonl',ls)
    s={}
    for arm in arms:
        group=[x for x in ls if x['arm']==arm]
        assert len(group)==86
        view={}
        for f in group[0]['was']:
            before={x['i'] for x in group if x['was'][f]}
            after={x['i'] for x in group if x['is_now'][f]}
            view[f]=dict(before=len(before),after=len(after),intersection=len(before&after),either=len(before|after),
                gained=sorted(after-before),lost=sorted(before-after))
        s[arm]=dict(changed=sum(x['changed'] for x in group),metrics=view)
        print(arm,s[arm]['changed'],[(k,c['before'],c['after']) for k,c in view.items()])
    assert s['b']['changed']==v['disagreements']==14
    dump(out/'summary.json',dict(summary=s,old=sha(old),now=sha(source),rows=sha(out/'cases.jsonl'),
                                source=sha(SRC/'reread.py'),n=86,api=0))
if __name__=='__main__':main(sys.argv[1])
