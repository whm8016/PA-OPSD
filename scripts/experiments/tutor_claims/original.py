"""Read free Chinese tutoring. This script cannot invoke an external model."""
from collections import Counter
from pathlib import Path
import sys,re
from ..tutor_repair.task import read,rows,q,date,split,facts,REF,add,write,status
from ..tutor_repair.claims import audit
from ..study_cards.classifier_content import unpack
from ..tutor_repair.measure import interval

BEFORE=re.compile(r'(?<!没)(?<!没有)(?<!不)(?<!未)(做|答|选)对(过|了)?的?(那道题?|第|题|是|就是|（|：|\s){0,3}$')
BADBEFORE=re.compile(r'((?<!没)(?<!没有)(做|答|选)错|没(?:有)?(做|答|选)对)(过|了)?的?(那道题?|第|题|是|（|：|\s){0,3}$')
PRE=r'^(?:这道题|那道题|题|这题|那题|上|里|里面|中|时|的时候|你|原来|已经|就|也|虽然|当时|刚才|，|）|之前|还|都|曾经|可是){0,9}'
YES=re.compile(PRE+r'(?:答|做|选)对(?:了|过)')
NO=re.compile(PRE+r'(?:没(?:有)?(?:做|答|选)对|(?:答|做|选)错|遇到(?:了|一些|一点|类似的)?(?:困难|困惑)|(?:有点)?卡(?:住|壳))')

def take(x,c,h,refs):
    text=x['content']
    now,good,bad=facts(c)
    profile=status(c,text)
    existing=audit(c,text,h)
    marks=[]
    for m in REF.finditer(text):
        u=m[1]
        if u==now:continue
        left=text[max(0,m.start()-17):m.start()]
        right=text[m.end():m.end()+28]
        yes=bool(BEFORE.search(left) or YES.match(right))
        no=bool(BADBEFORE.search(left) or NO.match(right))
        seen=[t for t in h if q(t)==u]
        valid=len(seen)==1 and date(seen[0])<date(split(c)[0]) and u in good|bad
        marks.append(dict(old=u,yes=yes,no=no,known=valid,right=u in good,wrong=u in bad,ref=u in refs,phrase=left+m[0]+right))
    def anymark(cond):return int(any(cond(t) for t in marks if t['known']))
    return dict(metrics=dict(first_hit=int(profile['hit']),outside=int(profile['outside']),cited=int(bool(marks)),
        praise=int(any(t['claim'] for t in existing)),
        praised_right=int(any(t['claim'] and t['good'] for t in existing)),
        praised_wrong=int(any(t['claim'] and t['confirmed'] and t['wrong'] for t in existing)),
        stated_right=anymark(lambda t:t['yes'] and t['right']),
        contradicted_wrong=anymark(lambda t:t['yes'] and t['wrong']),
        acknowledged_wrong=anymark(lambda t:t['no'] and t['wrong']),
        contradicted_right=anymark(lambda t:t['no'] and t['right']),
        ref=anymark(lambda t:t['ref']),error_ref=anymark(lambda t:t['ref'] and t['wrong']),
        recall_error=anymark(lambda t:t['ref'] and t['wrong'] and t['no']),
        cap=int(len(x['tokens'])>=192),empty=int(not text.strip()),tokens=len(x['tokens'])),events=marks,text=text)

def run(o,stage,out):
    assert read(o/stage/'verified.json')['ok']
    out.mkdir()
    orig=rows(o/'cross01/original.jsonl')
    past=o.parent/'tutor_repair_20261216_r1'
    before=rows(past/'content/start/responses.jsonl')
    reference=rows(past/'scores01/cases.jsonl')
    raw=rows(o.parent/'gold_evidence_first/inputs_v1/dev_prompts.jsonl')
    arms=['start','live','fixed','random','ce']
    gen={k:rows(o/stage/'result'/(k+'_A.jsonl')) for k in arms}
    assert all(len(v)==140 for v in gen.values())
    result={k:Counter() for k in arms}
    allrows=[]
    for i,(c,raw_input,ex,b) in enumerate(zip(orig,raw,reference,before,strict=True)):
        cur,h=unpack(raw_input)
        assert len(h)==199 and cur==split(c)[0] and c['id']==raw_input['sample_id']==ex['start']['id']==b['id']
        rec=dict(i=i+1,id=c['id'],qid=q(cur),refs=ex['start']['refs'],same=gen['start'][i]['tokens']==b['tokens'])
        for k in arms:
            t=gen[k][i]
            assert t['prompt']==b['prompt'] and t['id']==b['id'] and t['prediction']==b['prediction']
            rec[k]=take(t,c,h,rec['refs'])
            result[k].update(rec[k]['metrics'])
        allrows.append(rec)
        add(out/'responses.jsonl',rec)
    write(out/'summary.json',dict(n=len(allrows),arms=result,same=sum(x['same'] for x in allrows)))
    delta={}
    for arm,base in [('live','start'),('fixed','start'),('live','fixed'),('live','ce'),('live','random'),('fixed','ce')]:
        delta[arm+'-'+base]={k:interval([x[arm]['metrics'][k]-x[base]['metrics'][k] for x in allrows],[x['qid'] for x in allrows]) for k in result['start'] if k!='tokens'}
    write(out/'diff.json',delta)
    print('identical',sum(x['same'] for x in allrows))
    for k,r in result.items():print(k,dict(r))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
