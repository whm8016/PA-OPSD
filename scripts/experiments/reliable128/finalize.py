"""Publish a matched pair only after complete, explicitly reconciled reviews.
No training entry point and no API submission. Both roles have to pass together.
"""
from . import *
from .arbiter import first,reconcile,reviewer,A1,A2,ARMS,RISK,notes
from .judge import votes,authored,blind,controls
from .edition import row_records,quality
from .anchors import anchors,summary as old_spans
from .checks import checks
from .expanded import trace as full_trace
from .count import tables,alarms,summarise_controls,has,aggregate,subset
from .ledger import account
from .stress import assess
from .admission import certify,verify_file
from .state_read import verify as state_verify
from .release import delivery
from .updated import compare as confirm_release
from .guard import verify_input
from .natural import report as triage
from .lineage import run as verify_lineage
from collections import Counter
from .prepare import author
from .browse import build,probe
import sys

D=R/'final01'

def identical_inputs(raw,edited,history):
    generated=authored()
    bank={t['q']:t for t in rows(R/'math01/results.jsonl')}
    assert len(history)==len(raw)==len(edited)==len(generated)==128
    assert sha(R/'blind1/authored.jsonl')==sha(R/'blind2/authored.jsonl')
    assert read(R/'source01/manifest.json')['jobs']==sha(R/'source01/author.jsonl')
    before=rows(R/'source01/author.jsonl')
    for tag,arms in [('blind1',A1),('blind2',A2)]:
        d=R/tag
        m=read(d/'manifest.json')
        assert m['rules']==sha(SRC/'judge.py') and m['protocol']==sha(R/'预注册.md')
        assert m['input']==sha(R/'source01/cases.jsonl') and m['math']==sha(R/'math01/results.jsonl')
        assert m['author']==sha(d/'authored.jsonl')
        for x,t,g,j,value,meta,call in zip(raw,edited,history,before,rows(d/'texts.jsonl'),rows(d/'map.jsonl'),
                  rows(d/'jobs.jsonl'),strict=True):
            i=x['i']
            assert i==g['i']==t['i']==j['i']==meta['i']==value['i']==call['i']
            assert set(value)==set(arms)|{'i'}
            assert j['messages']==author(x)
            for key in arms:
                material=t[key] if key in ['R3','T3'] else generated[i]['R2'] if key=='R2' else x[key]
                assert value[key]==material
            # Use original input order, not the A1/A2 presentation order.
            query,labels=blind(x,{k:s for k,s in value.items() if k!='i'},bank[x['q']],tag=='blind2')
            assert query==call and labels==meta
            assert x['id'] not in str(call) and x['id'] not in str(j)
            if tag=='blind2':
                control=controls(x)
                assert all(control[k] not in t['R3']+t['T3'] for k in ('positive','negative'))
    return True

def conditional_counts(records):
    # These are descriptive checks for shortening and removing useful connections.
    def series(v):
        return dict(n=len(v),original_risk=sum(has(t['tags']['R0'],'PSM') for t in v),
              revised_risk=sum(has(t['tags']['R3'],'PSM') for t in v),
              original_link=sum(has(t['tags']['R0'],'L') for t in v),revised_link=sum(has(t['tags']['R3'],'L') for t in v),
              original_step=sum(has(t['tags']['R0'],'STEP') for t in v),revised_step=sum(has(t['tags']['R3'],'STEP') for t in v),
              original_tokens=sum(t['length']['R0'] for t in v),revised_tokens=sum(t['length']['R3'] for t in v))
    return dict(
       near_90pct=series([t for t in records if t['length']['R3']>=.9*t['length']['R0']]),
       not_shorter=series([t for t in records if t['length']['R3']>=t['length']['R0']]),
       no_link=series([t for t in records if not t['cited']]),
       longer_than_192=series([t for t in records if t['length']['R3']>192]),
       teacher_risk_only=[t['i'] for t in records if has(t['tags']['T0'],'HPSM') and not has(t['tags']['R0'],'HPSM')],
       ce_unchanged=[t['i'] for t in records if t['method']=='unchanged'],
       ce_replaced=[t['i'] for t in records if t['method']=='replace'],
       previous_incomplete=[t['i'] for t in records if t['prior']in ('AO','BA','AB')],
       old17=[t['i'] for t in records if t['prior']=='AA'],
       ce_math_excluding_51=[t['i'] for t in records if t['i']!=51 and 'M' in t['tags']['R0']],
       candidate_issue=[t['i'] for t in records if any(t['reviews'][1][k]['additional_review'] for k in ['R3','T3'])],
       correction_cost={arm:dict(changed=sum(t['body'][arm]!=t['body']['R3'] for t in records),
                               lost_usable=[t['i']for t in records if 'L'in t['tags'][arm] and 'L'not in t['tags']['R3']])
                        for arm in ('R0','R1','R2')})

def final_gate(data,control,trace,rollup):
    assert len(data)==len(trace)==len(control['tests'])==128
    for t,x,u in zip(data,control['tests'],trace,strict=True):
        assert t['i']==x['i']==u['i']
        assert all(t['reviews'][1][k]['post']==t['tags'][k] for k in A2)
        for k in ['R3','T3']:
            assert not set(RISK)&set(t['tags'][k]) and 'N'in t['tags'][k]
            assert ('L' in t['tags'][k])==bool(t['cited'])
        assert t['cited'] or t['skip']
        assert u['unchanged_public'] and u['new_updates']==0 and not u['new_gradients_measured'] and u['untruncated']
        assert all(x['guard'].values())
        if t['prior']=='AA':
            assert 'P'in t['tags']['R0'] and 'original17' in t['samples']
            assert x['tuned_short_regex'] and not x['exact_in_R3'] and not x['exact_in_T3']
        if any('L'in t['tags'][k]for k in A1) and 'L'not in t['tags']['R3']:
            assert t['skip'] and t['transfer']=='空'
    assert control['groups']['all']['code']['exact_pair']==128
    assert all(control['groups'][k]['n']==32 for k in ('正误','过程','等式','上限'))
    assert all(rollup['evidence']['all'][arm]['full']==128 for arm in ['R3','T3'])
    # Corresponding old records, different outcomes, same question.
    a,b=data[8],data[108]
    assert a['q']==b['q']=='2288' and a['cited']==b['cited']==['2287']
    assert a['local_guard']['words'][0]['value']=='错误' and b['local_guard']['words'][0]['value']=='正确'
    return dict(status='reviewed_static_material_only',codex_read=128,blind1=128,blind2=128,manual_human_gold=False,
         automatic_evaluator_certified=False,material_only=True,pending_flagged_risks=0,
         new_fit_people=0,new_gradient_probe=0,new_training_steps=0,new_dev_generation=0,new_content=0,
         new_diagnosis=0,heldout_used=False,no_deployment_result=True,
         eligibility='仅供后续在用户安排下做技术验收。自动筛查未获独立验证。')

def collect():
    assert __debug__
    source=verify_input()
    raw=cases()
    templates,prev=first()
    post,missing,fail=reconcile(2,{t['i']:t for t in prev})
    assert not missing and not fail
    b1,e1=votes('blind1');b2,e2=votes('blind2')
    assert not e1 and not e2 and len(b1)==len(b2)==128
    base={t['i']:t for t in post}
    desk=reviewer()
    markers=anchors(base)
    full,long=full_trace(base)
    assert identical_inputs(raw,templates,full)
    pack,trace,display,details,sentence_map=row_records(templates,post,desk,rows(R/'blind1/texts.jsonl'),markers)
    for x,y,w,f,z in zip(prev,post,display,full,details,strict=True):
        assert x['i']==y['i']==w['i']==f['i']==z['i']
        w.update(reviews=[x['blind'],y['blind']],backcheck=f)
    a1=alarms(b1,rows(R/'blind1/texts.jsonl'),A1)
    a2=alarms(b2,rows(R/'blind2/texts.jsonl'),A2)
    count=tables(post,b1,b2)
    count['codex_before']=aggregate(list(desk.values()),ARMS)
    count['after_first']=aggregate(prev,ARMS)
    control=summarise_controls(checks(templates),b2)
    stress,extra=assess(raw,templates,markers,post)
    stats=quality(display)
    grade=final_gate(display,control,trace,count)
    released,rinfo=delivery(templates,display,details,pack,trace,sentence_map)
    metrics=confirm_release(pack,released,rinfo)
    ledger,spend=account()
    inline=conditional_counts(display)
    card_replay=state_verify()
    assert card_replay['draft']==sha(R/'repair01/draft.jsonl')
    meta=dict(gate=grade,summary=count,shape=stats,examples=inline,matched=old_spans(markers),state=card_replay,release=rinfo,output_metrics=metrics,natural=triage(display,prev),
        lineage=verify_lineage()['seen'],
        full_history=long,stress=extra,controls={k:v for k,v in control.items() if k!='tests'},
        alarms=dict(first=dict(a1['stats']),second=dict(a2['stats']),crosscheck1=len(notes(1)),crosscheck2=len(notes(2))),
        preexisting_regex=sum(bool(z.get('initial_short_regex')) for z in control['tests']),
        new_regex=sum(bool(z.get('tuned_short_regex')) for z in control['tests']),
        spend=spend,previous=read(R/'replay01/manifest.json'),inputs=source,limits=dict(
            longest_public=max(t['public_len'] for t in trace),longest_teacher=max(t['teacher_len'] for t in trace),
            gold_labels=sum(t['ce_len'] for t in trace),max_gold=max(t['ce_len'] for t in trace),
            max_public_and_gold=max(t['public_len']+t['ce_len'] for t in trace),context=32768,generation=192),
        new_inputs_sha=digest(pack),old_inputs_sha=digest(rows(FIT)),rules='原文与证据优先，模型匿名复核保留分歧')
    proof=[dict(v,text=x['T']) for v,x in zip(details,released,strict=True)]
    certify(pack,rows(FIT),meta,proof,read(PANEL)['fit'])
    data={'round2.jsonl':post,'trace.jsonl':trace,'cases.jsonl':display,'amend.jsonl':details,
          'sentences.jsonl':sentence_map,'evidence.jsonl':markers,'history.jsonl':full,'controls.jsonl':control['tests'],
          'issues1.jsonl':a1['items'],'issues2.jsonl':a2['items'],'calls.jsonl':ledger,
          'stress.jsonl':stress,'delivery.jsonl':released,'summary.json':meta,'fit.jsonl':pack}
    json.dumps(data,ensure_ascii=False,allow_nan=False)
    return data

def publish(data):
    d=D
    d.mkdir(exist_ok=True)
    # Write the candidate only after every check above passed. No caller schedules it.
    assert list(data)[-1]=='fit.jsonl'
    proof={k:freeze(d,k,z) for k,z in data.items()}
    rd=R/'逐人对照.html'
    build(data['cases.jsonl'],rd,True)
    vis=probe(rd,True)
    assert vis['source']==sha(rd)
    files=[f for f in sorted(SRC.iterdir()) if f.suffix in ('.py','.tsv','.html')]
    steps=['source01','math01','replay01','desk01','blind1','repair01','blind2','state01','option01','blind3','blind4','blind5','source_route01','package_check01','package_check02','overlap01','lineage01']
    base={k:sha(R/k/'manifest.json') for k in steps}
    before={k:sha(R/k) for k in ['预注册.md','图题与复核补充.md','局部修订执行说明.md','卡外记录复查说明.md','原句回填测试约定.md','旧题选项补查说明.md','旧题指代补查说明.md','交付长度与提问补查说明.md','题号交集补查说明.md','起点材料补查说明.md','新旧题区分补查说明.md']}
    m=dict(input=base,design=before,output=proof,code={f.name:sha(f) for f in files},browser=vis,run='reliable128_20261221_r1')
    freeze(d,'manifest.json',m)
    verify_file(d/'fit.jsonl')
    return m

def verify():
    m=read(D/'manifest.json')
    for k,v in m['input'].items():assert sha(R/k/'manifest.json')==v,k
    for k,v in m['design'].items():assert sha(R/k)==v,k
    for k,v in m['output'].items():assert sha(D/k)==v,k
    for k,v in m['code'].items():assert sha(SRC/k)==v,k
    assert sha(R/'逐人对照.html')==m['browser']['source']
    verify_file(D/'fit.jsonl')
    data=collect()
    for k,z in data.items():
        p=D/k
        assert (rows if p.suffix=='.jsonl' else read)(p)==z,k
    return m

if __name__=='__main__':
    assert __debug__
    cmd=sys.argv[1]
    if cmd=='verify':record=verify()
    elif cmd=='publish':record=publish(collect())
    else:raise ValueError(cmd)
    print('verified',record['run'],record['output']['fit.jsonl'])
    s=read(D/'summary.json')
    for k in ['evidence','first','second']:print(k,s['summary'][k]['all'])
    print('calls',s['spend']['total'],'gate',s['gate'])
