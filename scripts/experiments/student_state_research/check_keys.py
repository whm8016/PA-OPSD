"""Read static answer keys only for items visible to the 420 training users; never into training features."""
from common import *
from algebra import calc
from collections import Counter
OFFICIAL=ROOT/'data/xes3g5m/official/XES3G5M/metadata/questions.json'
def decode(q,rec):
    a=rec['answer']
    if rec['type']=='填空':
        fields=[re.sub(r'\s*[.。]\s*$','',x.replace('$','').strip()) for x in a]
        return [int(x) for x in fields] if all(x.isdigit() for x in fields) else None
    assert rec['type']=='单选' and len(a)==1
    opt=rec['options'][a[0]]
    if q in ('419','421'):
        ex=opt.replace('$','').replace(r'\div','/').strip()
        val=calc(ex);assert val.denominator==1
        return [int(val)]
    values=list(map(int,re.findall(r'\d+',opt)))
    # The stated entities in these two choices appear in reverse stem order.
    if q=='2476':
        assert '故事书' in opt and '连环画' in opt and opt.index('故事书')<opt.index('连环画')
        return values[::-1]
    if q=='2478':
        assert '梨' in opt and '苹果' in opt and opt.index('梨')<opt.index('苹果')
        return values[::-1]
    return values
def run(out,cat='catalogue01',formula='formula02'):
    c=source(cat);m=source(formula)
    train=SRC/'inventory01/items.jsonl'
    for file in [train,SRC/'algebra02/samples.jsonl']:checkfile(file,read(source('lock01')/'inputs.json')[str(file.relative_to(ROOT))])
    sign(out,[OFFICIAL,train,m/'training_only.jsonl',c/'items.jsonl',SRC/'algebra02/samples.jsonl',source('item_review01')/'training_only.jsonl'])
    allowed={x['q']:x for x in rows(train)}
    prev={v['q']:v for v in rows(SRC/'algebra02/samples.jsonl') if v['active'] and not v['aux']}
    hold={v['q']:v for v in rows(source('item_review01')/'training_only.jsonl')}
    answers={x['q']:x['values'] for x in rows(m/'training_only.jsonl')}
    catalog={v['question_id']:v for v in rows(c/'items.jsonl')}
    assert set(answers)=={k for k,v in catalog.items() if v['math']}
    static=read(OFFICIAL)
    assert len(allowed)==5103 and set(prev)<=set(allowed) and set(hold)<=set(allowed)
    report=[]
    for q in sorted(set(allowed)&set(answers),key=int):
        it=catalog[q];x=answers[q]
        assert q in allowed
        record=static[q]
        assert record['type']==it['kind']
        key=decode(q,record)
        old=prev.get(q)
        raw=old['values'] if old and not old['partial'] else None
        second=hold.get(q,{}).get('answers')
        report.append(dict(q=q,cluster=it['cluster'],kind=it['kind'],image=it['has_image'],group=it['kind']+('图' if it['has_image'] else '文'),
            op=it['math']['op'],readout=x,reference=key,verified=None if key is None else x==key,
            hold=second==x if second is not None else None,previous=raw==x if raw is not None else None,fold=allowed[q]['item_fold']))
    del static
    def describe(items):
        return dict(n=len(items),clusters=len(set(v['cluster'] for v in items)),confirmed=sum(r['verified'] is True for r in items),
            unparsed=[x['q'] for x in items if x['verified'] is None],mismatch=[x['q'] for x in items if x['verified'] is False],
            old=sum(v['previous'] is True for v in items),old_conflicts=[v['q'] for v in items if v['previous'] is False],
            pilot=sum(v['hold'] is True for v in items),pilot_conflicts=[v['q'] for v in items if v['hold'] is False])
    scope={k:describe([v for v in report if v['group']==k]) for k in sorted(set(v['group'] for v in report))}
    summary=dict(training_only=True,all=describe(report),strata=scope,by_operation={k:describe([v for v in report if v['op']==k]) for k in sorted(set(v['op'] for v in report))},
        other_no_answer_access=len(answers)-len(report),previous_coded=len(prev),independent_reviewer=False,not_read='no student labels, analyses or external-only item answers in this check')
    lines(out/'training_only.jsonl',report);save(out/'verified.json',summary)
    print(summary['all'])
