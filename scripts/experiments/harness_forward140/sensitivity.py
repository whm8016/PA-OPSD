"""Post hoc stability checks. No relabelling, gold changes, omitted students or API calls."""
from .common import *
from collections import Counter,defaultdict
from fractions import Fraction
from .paired_metrics import paired
import sys,copy

def flip(records,key):
    # Exact enumeration under a hypothetical, exchangeable sign for each problem.
    values=defaultdict(int)
    for record in records:
        arm=record['arms']
        values[record['qid']]+=int(arm['new']['metrics'][key])-int(arm['old']['metrics'][key])
    active=[n for n in values.values() if n]
    mass=Counter({0:1})
    for n in active:
        nxt=Counter()
        for s,count in mass.items():
            nxt[s+n]+=count
            nxt[s-n]+=count
        mass=nxt
    assert sum(mass.values())==2**len(active)
    obs=sum(active)
    tail=sum(n for s,n in mass.items() if abs(s)>=abs(obs))
    return dict(clusters=len(values),nonzero=len(active),observed=obs,exact_tail=tail,
                possible=2**len(active),p=float(Fraction(tail,2**len(active))),distribution=mass)

def run(out,bundle):
    source=bundle/'students.jsonl';assert sha(source)==read(bundle/'status.json')['students']
    dump(out/'config.json',dict(data=sha(source),source=sha(Path(__file__)),api=0,
        purpose='post hoc sensitivity only',statistics='problem-level paired sign flips; not randomized causal inference'))
    data=rows(source)
    dup=[];noise={}
    for x in data:
        old=x['arms']['new'];new=x['arms']['retrained']
        if old['key'] and old['key']==new['key']:
            assert old['content']==new['content'] and old['source']!=new['source']
            dup.append(dict(i=x['i'],key=old['key'],first=old['scores'],second=new['scores']))
    for k in ['new','retrained']:
        temp=copy.deepcopy(data)
        other='new' if k=='retrained' else 'retrained'
        for z in dup:
            p=temp[z['i']-1]['arms']
            p[other]['metrics']['content']=p[k]['metrics']['content']
        noise[k]=paired(temp,'new','retrained')['metrics']['content']
    extra={}
    for k in ('old','new','retain','retrained'):
        docs=[z['arms'][k] for z in data]
        extra[k]=dict(content_risk_high=[x['i'] for x in data if x['arms'][k]['metrics']['high_history_with_risk']],
                      questions_with_risk=len({x['qid'] for x in data if x['arms'][k]['metrics']['risk']}),
                      direct_answers=sum('D' in x['mark']['flags'] for x in docs),
                      all_hail=sum(x['content'].strip().startswith('小同学') for x in docs),
                      visible_words=sum(x['metrics']['visible_tokens'] for x in docs),
                      score_hist=Counter(x['metrics']['content'] for x in docs))
    summary=dict(test={n:flip(data,n) for n in ['risk','strict','R','Q','broad']},duplicate_inputs=dup,
                 tie_both_to_same_score=noise,further_details=extra)
    dump(out/'report.json',summary)
    print('verified',len(data),len(dup))
if __name__=='__main__':run(Path(sys.argv[1]),ROOT/sys.argv[2])
