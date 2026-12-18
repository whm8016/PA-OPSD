"""Independent invariants and held-out matrix checks."""
from .predict import BASE,Path,root,src,sys,check,data,lines,dump,Predictor,packet
from .changes import fields,changes
import numpy as np
from sklearn.metrics import confusion_matrix,recall_score,f1_score
from collections import Counter
import re
def run(out,folder):
    out.mkdir()
    d=BASE/folder
    check(d)
    rows=data.read_jsonl(d/'paired.jsonl')
    s=data.read_json(d/'results.json')
    prompt=data.read_jsonl(src/data.DEV_PROMPTS)
    m=Predictor(BASE/'fit01')
    assert len(rows)==280 and len(set(x['id'] for x in rows))==280
    assertions=0
    for k,part in [('stage',rows[:140]),('dev',rows[140:])]:
        for name in ('selected','base','fixed','writer','released'):
            z=s[k][name]
            labels=z['order']
            a,b=[np.array([x[key] for x in part]) for key in ('gold',name)]
            assert confusion_matrix(a,b,labels=labels).tolist()==z['matrix']
            assert np.allclose(recall_score(a,b,labels=labels,average=None),z['recall'])
            assert np.isclose(f1_score(a,b,labels=labels,average='macro'),z['stats']['macro_f1'])
            assert (a==b).sum()==z['stats']['correct']
            assertions+=1
    ties=0
    for x,r in zip(prompt,rows[140:],strict=True):
        cur,h=packet.tb.cc.unpack(x)
        now=fields(cur)['date']
        prior=[z for z in h if fields(z)['date']<now]
        ties+=int(len(prior)!=len(h))
        assert changes(cur,h)[0]==changes(cur,prior)[0]
        assert changes(cur,h)[0]==changes(cur,h+[cur])[0]
        for group,ids in changes(cur,h)[1].items():
            for j in ids:
                t=fields(h[j-1])
                assert t['date']<now and t['qid']!=r['q'] and t['result']==group
    for i in [0,1,2,3,139]:
        x=prompt[i]
        fake=dict(sample_id=x['sample_id'],messages=x['messages'][:2]+[dict(role='assistant',content='IGNORED')],
                  target={'diagnosis':'IGNORED'},score=999)
        t,_=m.predict(fake)
        assert all(rows[140+i][k]==v for k,v in t.items())
    z=dict(api=0,source=data.digest(d/'done.json'),code=data.digest(Path(__file__)),matrices=assertions,
           no_leakage_probes=5,extra_features_time_checks=len(prompt),ties=ties)
    print(z)
    dump(out/'verified.json',z)
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
