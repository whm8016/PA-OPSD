"""Same current and historical problem texts, contrasting observed historical outcomes."""
from . import *
from .neighbors import RULE,checked,SPECS
from .tables import row,save,tab,names
from collections import defaultdict,Counter
from itertools import product
import sys
REVIEW=S/'switch.tsv'
VISIBLE=set('CWMQ')
DECIDED=set('CW')

def eligible(survey,allowed):
    groups=defaultdict(dict);mixed=set()
    for d in survey:
        i=d['i']
        if i not in allowed: continue
        for text in d['old']:
            old=text.splitlines()[0].strip('[]')
            key=(d['q'],old,d['current'].split('知识点')[0].strip(),text.split('知识点')[0].strip())
            label={'正确':'C','错误':'W'}[text[-2:]]
            if i in groups[key] and groups[key][i]!=label:mixed.add((key,i))
            groups[key][i]=label
    present={k:{i:l for i,l in v.items() if (k,i) not in mixed} for k,v in groups.items()}
    return {k:v for k,v in present.items() if len(set(v.values()))==2},mixed

def compare(yes,no):
    """First student's card records a correct answer. Second one's records an error."""
    return dict(both_named=yes in VISIBLE and no in VISIBLE,
            both_match=(yes,no)==('C','W'),any_wrong=yes=='W' or no=='C',
            both_correct_claim=yes==no=='C',no_verdict=yes not in DECIDED or no not in DECIDED)

def marks(survey):
    result={}
    for l in REVIEW.read_text('utf8').splitlines():
        n,old,codes,why=l.split(maxsplit=3);i=int(n)
        texts=survey[i-1]['answers']
        assert len(codes)==len(texts) and len(set(texts))==len(texts)
        assert set(codes)<=VISIBLE|set('-U') and (i,old) not in result
        assert all('['+old+']' not in text or c in VISIBLE for c,text in zip(codes,texts))
        result[i,old]=(codes,why)
    return result

def tally(values,pairs,scope,with_id=False):
    items=[a for a in values if a['scope']==scope]
    pair_list=[p for p in pairs if p['scope']==scope]
    cols={}
    for k in SPECS:
        a=[z for z in items if z['arm']==k]
        b=[p for p in pair_list if p['arm']==k and p['number_only']==with_id]
        seen=[z for z in a if z['number'] or not with_id]
        claim=[z for z in seen if z['code'] in DECIDED]
        cols[k]=dict(n=len(a),people=len({z['i'] for z in a}),groups=len({(z['q'],z['old']) for z in a}),
                yes=sum(z['actual']=='C' for z in a),no=sum(z['actual']=='W' for z in a),
                named=sum(z['code'] in VISIBLE for z in seen),code=dict(Counter(z['code'] for z in seen)),
                accurate=sum(z['code']==z['actual'] for z in claim),wrong=sum(z['code']!=z['actual'] for z in claim),
                pairs=len(b),**{m:sum(z[m] for z in b) for m in compare('C','W')})
    return cols

def run(tag):
    out=R/tag;out.mkdir()
    dev,survey,keys,texts=checked()
    labels=marks(survey)
    observations=[];matches=[];summary={};mixed={}
    for scope in ['all','strict']:
        cohort={i for (i,k),x in texts.items() if scope=='all' or x['strict']}
        assert len(cohort)==(140 if scope=='all' else 72)
        groups,omit=eligible(survey,cohort)
        assert len({key[:2] for key in groups})==len(groups)
        if scope=='all':
            assert {(i,key[1]) for key,d in groups.items() for i in d}==set(labels)
        mixed[scope]=[(i,*key[:2]) for key,i in sorted(omit)]
        for (q,old,question,recalled),d in groups.items():
            for model in SPECS:
                view={}
                for i,actual in d.items():
                    code,reason=labels[i,old]
                    j=keys[str(i)][model];c=code[j];x=texts[i,model]
                    pin=old in x['visible']
                    assert not pin or c in VISIBLE
                    v=dict(scope=scope,i=i,q=q,old=old,question=question,recalled=recalled,actual=actual,code=c,number=pin,
                           arm=model,answer=chr(j+97),source=x['response'],explanation=reason)
                    view[i]=v;observations.append(v)
                for yes,no in product([i for i,l in d.items() if l=='C'],[i for i,l in d.items() if l=='W']):
                    for pin in (True,False):
                        a,b=[view[i]['code'] if (not pin or view[i]['number']) else '-' for i in [yes,no]]
                        matches.append(dict(scope=scope,q=q,old=old,arm=model,yes=yes,no=no,reply_yes=a,reply_no=b,
                                    number_only=pin,**compare(a,b)))
        summary[scope]=tally(observations,matches,scope)
        summary[scope+'_id_only']=tally(observations,matches,scope,True)
    lines(out/'observations.jsonl',observations);lines(out/'pairs.jsonl',matches)
    dump(out/'summary.json',summary)
    dump(out/'verified.json',dict(dev=140,api=0,excluded=mixed,rule=sha(RULE),marks=sha(REVIEW),script=sha(__file__),
           input=sha(R/'ratings01/verified.json'),helper=sha(S/'neighbors.py'),
           files={f.name:sha(f) for f in out.iterdir()},reviewer='Codex, retrospective, single reader'))
    print(summary['all']['b6'],mixed)
if __name__=='__main__':run(*sys.argv[1:])
