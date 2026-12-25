"""Independently replay branch choice, normalization and token masks."""
import math
from . import rows,read,PRIOR,DK,SRC
from collections import Counter
def verify_scope(job):
    v=job/'result';mode=read(job/'payload/bind.json')['method']
    pts=rows(v/'rollouts.jsonl')
    cal=rows(v/'calibration.jsonl')
    tag=(SRC.parent/'tutor_harness20/observed.psv').read_text('utf8').splitlines()
    assert len(tag)==128 and len(pts)==len(cal)
    cross=Counter()
    for i,(x,y,z) in enumerate(zip(pts,cal,rows(DK/'draft.jsonl'))):
        assert x['id']==y['id']==z['id']
        first,qid,val=tag[i].split('|')[:3]
        assert int(first)==i and y['accepted']==(y['scores'][0]>y['scores'][1])
        cross[val+'_'+('accepted' if y['accepted'] else 'rejected')]+=1
    b1=rows(PRIOR/'b1_fit01/result/rollouts.jsonl')
    count=Counter()
    for k,(x,y) in enumerate(zip(pts,b1)):
        assert x['teacher']==y['teacher'] and x['prompt']==y['prompt']
        assert len(x['group'])==3 and x['tokens']==x['group'][0]
        flags=[a>b for a,b in x['logit_ab']]
        assert x['positive']==flags and len(flags)==3
        count.update({'accepted':sum(flags),'ks':3,'mixed':int(0<sum(flags)<3),
            'agreed':sum(a*b<0 for a,b in x['logit_ab']),
            'ties':sum(a*b==0 for a,b in x['logit_ab'])})
        loss=0.
        for i,(seq,ok,g,w) in enumerate(zip(x['group'],flags,x['grad'],x['weight'],strict=True)):
            assert 0<len(seq)==len(g['norm'])<=192 and max(g['norm'])>0
            s=[j for j,v in enumerate(flags) if v==ok]
            scores=[(x['student_nll'][j] if ok else -x['teacher_nll'][j]) for j in s]
            weight=1/len(s) if mode=='uniform' else math.exp(scores[s.index(i)])/sum(math.exp(v) for v in scores)
            assert abs(w-weight)<1e-8
            count['nonuniform_replies']+=int(abs(w-1/len(s))>1e-6)
            if ok:assert abs(g['weighted']-w*x['student_nll'][i])<.001
            if k<4:assert g['error']<.012
            loss+=g['weighted']
        assert abs(loss-x['loss'])<1e-6 and loss>0
    return dict(count,first_step_proxy=dict(cross))
