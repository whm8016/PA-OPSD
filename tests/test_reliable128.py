"""No calls or training. Check the audit pipeline against the actual fixed LongTutor panel."""
from collections import Counter
import copy
import json
import pytest
from scripts.experiments.reliable128 import R,FIT,read,rows,cases,sha,digest,section,encode,ids,TASK_CAP
from scripts.experiments.reliable128 import arbiter,checks,guard,preserve,expanded,anchors
from scripts.experiments.reliable128.edition import rebuild,payload,retention
from scripts.experiments.reliable128.judge import controls,unpack,blind
from scripts.experiments.reliable128.count import paired,aggregate,both_paths,has
from scripts.experiments.reliable128.requests import consumed
from scripts.experiments.reliable128.local import flags

@pytest.fixture(scope='module')
def audited():
    x=arbiter.reviewer()
    for n in [1,2]:
        for (i,k),v in arbiter.notes(n).items():x[i][k]=arbiter.apply_reading(x[i][k],v['action'])
    return x

@pytest.fixture(scope='module')
def data():
    return cases(),preserve.compose(),rows(FIT)

def test_frozen_panel_and_unchanged_public(data):
    info=guard.verify_input()
    assert info['n']==128 and info['pool']==420 and info['dev_ids_only']==140
    assert info['same_student']==info['same_current']==0
    assert info['items']==309 and info['before']+info['equal_excluded']==128*199
    assert info['equal_excluded']==143
    old,new,source=data
    assert len(set(k['q'] for k in old))==57
    assert Counter(t['source'] for t in old)==dict(DK=115,expert=13)
    assert sum(t['picture'] for t in old)==46
    for t,z,s in zip(old,new,source,strict=True):
        p,meta=payload(t,z,s)
        assert meta['unchanged_public'] and meta['new_updates']==0
        assert p['prediction']==s['prediction'] and encode(p['public'])==encode(s['public'])
        assert p['content'] not in section(p) and section(p) not in str(p['public'])
        assert meta['ce_label_logit_range']==[len(encode(s['public']))-1,len(encode(s['public']))+len(ids(z['R3']))]
        assert meta['teacher_generation_first_logit']==len(encode(p['teacher']))-1

def test_raw_evidence_and_time(data,audited):
    history,meta=expanded.trace(audited)
    assert (meta['n'],meta['full'],meta['early'],meta['ties'],meta['visible'])==(128,25472,25329,143,309)
    assert len(meta['explicit']['outside'])==9 and meta['explicit']['n_people']==8
    assert {v['source'] for v in meta['explicit']['outside']}=={'expert'}
    assert set(v['question'] for v in history[12]['findings']['T0']['evidence'])=={'4464','1502'}
    assert history[77]['findings']['T0']['status']=='earlier'
    assert history[119]['findings']['T0']['status']=='tied'
    assert history[65]['findings']['R0']['status']=='conflict'
    for t,z in zip(data[0],data[1],strict=True):
        visible=guard.events(t)
        assert all(visible[w['old']]==w['record'] and digest(visible[w['old']])==w['record_sha'] for w in z['ce_proof'])
        if not z['ce_proof']:assert z['skip_reason'] and z['proof'] is None
        else:assert z['proof']['old'] in {u['old'] for u in z['ce_proof']}

def test_adversarial_events_blocked(data):
    for k in (8,108):
        t,z,src=(v[k] for v in data)
        bad=copy.deepcopy(z)
        bad['ce_proof'][0]['record']=data[1][116-k]['ce_proof'][0]['record']
        bad['ce_proof'][0]['record_sha']=digest(bad['ce_proof'][0]['record'])
        with pytest.raises(AssertionError):guard.validate(t,bad)
        wrong=copy.deepcopy(t)
        record=wrong['history'][0]
        when=guard.date(record)
        wrong['history'][0]=record.replace(when,guard.date(t['header']))
        wrong['card']['可引用历史']=wrong['history']
        with pytest.raises(AssertionError):guard.events(wrong)
        with pytest.raises(AssertionError):payload(t,z,dict(src,public=data[2][116-k]['public']))

def test_same_math_different_person(data):
    raw,draft,_=data
    assert raw[8]['q']==raw[108]['q']=='2288'
    for j,res in [(8,'错误'),(108,'正确')]:
        t,z=raw[j],draft[j]
        assert z['proof']['old']=='2287' and z['proof']['result']==res
        assert guard.validate(t,z)['words'][0]['value']==res
        assert '很快' not in z['R3'] and '当时你用了' not in z['T3']
        assert '被除数＝除数×商＋余数' in z['R3'] and '2019' in z['R3']
        assert '49份再多19' in z['T3']
    assert draft[8]['T3'].replace('当次错误','当次正确')==draft[108]['T3']

def test_math_and_pair_injections(data):
    _,new,_=data
    r=checks.checks(new)
    assert len(r)==128 and all(all(x['guard'].values()) for x in r)
    assert all(x['program_negative']==x['kind'] and x['program_positive']=='OK' for x in r)
    assert all(n==32 for n in Counter(x['sub'] for x in r).values())
    assert len([x for x in r if x.get('prior17')])==17
    assert all(not x['exact_in_R3'] and not x['exact_in_T3'] for x in r if x.get('prior17'))
    assert len({x['question'] for x in r if x['holdout']} & {x['question'] for x in r if not x['holdout']})==0
    assert guard.short_check(data[0][0],'这是新措辞，不能自动判定。')=='REVIEW'
    for j,bad in [(77,'（1,11）'),(41,'30除以人数，余数应该是5')]:
        z=new[j]
        assert bad not in z['R3']
        assert checks.rejected(data[0][j],z,'R3',data[0][j]['R0'])

def test_diffs_and_old_gradients(data,audited):
    spans=anchors.anchors(audited)
    historical=rows(R/'replay01/trace.jsonl')
    assert len(historical)==len(spans)==128
    assert sum(t['ce_positive'] for t in historical)==22570
    assert sum(t['kl_positive'] for t in historical)==21594
    assert anchors.summary(spans)['old17_tokens']==202
    for t,z,u in zip(data[0],data[1],spans,strict=True):
        assert rebuild(t['R0'],z['from_R0'])==z['R3'] and rebuild(t['T2'],z['teacher_diff'])==z['T3']
        for k in ('R0','T0'):
            assert {a['tag']for a in u[k]}==set(audited[t['i']][k])&set(arbiter.RISK)
            for a in u[k]:
                assert t[k][slice(*a['chars'])]==a['quote']
                if k=='R0':assert a['positive']==a['ce'][1]-a['ce'][0]>0
    with pytest.raises(AssertionError):rebuild('no',[dict(start=1,end=2,old='z',new='x')])

def test_parser_rejects_missing_and_wrong_versions(data):
    t=data[0][0]
    proof=rows(R/'math01/results.jsonl')[0]
    material={'T0':t['T0'],'R0':t['R0']}
    _,mapping=blind(t,material,proof,True)
    v={k:{'N':1,'L':0,'issues':[['P','不存在的引文','查不到']]} for k in mapping['map']}
    v.update({k:'OK' for k in mapping['key']})
    js=json.dumps(v)
    z=unpack(js,mapping,material)
    assert z['T0']['issues'][0]['located'] is False
    with pytest.raises(AssertionError):unpack(js,mapping,dict(material,R0='换了一篇'))
    with pytest.raises(AssertionError):unpack('{}',mapping,material)
    with pytest.raises(ValueError):unpack(js[:-1],mapping,material)
    assert 0<len(consumed())<=TASK_CAP<=1000

def test_paired_denominators(audited):
    cases=list(audited.values())
    metrics=aggregate(cases,arbiter.ARMS)
    assert [metrics[k]['R0']['n'] for k in ('all','DK','expert','text','picture','old17','single5','new93')]==[128,115,13,82,46,17,5,93]
    assert metrics['all']['R0']['n']==metrics['all']['R3']['n']
    d=paired(cases,arbiter.ARMS,[('R0','R3')])['R0-R3']
    for metric,r in d.items():
        assert r['both']+r['neither']+len(r['before_only'])+len(r['after_only'])==128
        assert round((r['after']-r['before'])*100/128,3)==r['change_pp']
        assert r['before']==metrics['all']['R0'][metric] and r['after']==metrics['all']['R3'][metric]
    assert d['HPSM']['q']==57
    assert has('PMN','STEP')==1 and has('MAN','STEP')==0 and has('LMN','SAFE_LINK')==0
    assert flags('LPSLH')=='HPSL'
def test_additional_reading_and_identity_on_revisions(data,audited):
    from scripts.experiments.reliable128.stress import assess
    from scripts.experiments.reliable128.admission import certify
    from scripts.experiments.reliable128 import make_tea
    raw,draft,src=data
    spans=anchors.anchors(audited)
    new,stats=assess(raw,draft,spans,list(audited.values()))
    assert len(new)==128
    assert stats['location']['HPSM']['n']==sum(has(t['T0'],'HPSM')for t in audited.values())
    assert stats['location']['HPSM']['example']>=1
    assert stats['original17_in_teacher']==0
    assert all(stats[k]['all']['eligible']>stats[k]['all']['rejected'] for k in ('R0','T0'))
    records=[dict(s,content=z['R3'],teacher=make_tea(s,z['T3'])) for z,s in zip(draft,src)]
    trace=[dict(i=z['i'],text=z['T3'],final_teacher=digest(z['T3']),final_ce=digest(z['R3'])) for z in draft]
    summary={'gate':dict(status='reviewed_static_material_only',pending_flagged_risks=0),'new_inputs_sha':digest(records)}
    keys=[s['id']for s in src]
    assert certify(records,src,summary,trace,keys)
    for change in ('content','teacher','id','public','prediction'):
        corrupt=copy.deepcopy(records)
        if change=='content':corrupt[0]['content']+='你昨天解这题很快。'
        elif change=='teacher':corrupt[0]['teacher'][1]['content']+='之前你是用画线段图做的。'
        elif change=='id':corrupt[0],corrupt[1]=corrupt[1],corrupt[0]
        elif change=='public':corrupt[0]['public'][1]['content']+='\n提示'
        else:corrupt[0]['prediction']=None
        with pytest.raises(ValueError):certify(corrupt,src,summary,trace,keys)
def test_stream_validity_and_missing_end_signal():
    from scripts.experiments.reliable128.requests import read_stream,MODEL
    from openai.types.chat import ChatCompletionChunk
    def chunk(content=None,end=None,receipt=False):
        return ChatCompletionChunk(id='local',created=0,object='chat.completion.chunk',model=MODEL,
            choices=[] if receipt else [dict(index=0,delta={'content':content},finish_reason=end)],
            usage=dict(prompt_tokens=11,completion_tokens=9,total_tokens=20) if receipt else None)
    token=[chunk(),chunk('{"结论":'),chunk('"正确"}')]
    assert read_stream(token,MODEL)['choices'][0]['finish_reason']=='stream_incomplete'
    obj=read_stream(token+[chunk(end='stop'),chunk(receipt=True)],MODEL)
    assert obj['choices'][0]['message']['content']=='{"结论":"正确"}' and obj['usage']['total_tokens']==20
    assert read_stream(token+[chunk(end='length')],MODEL)['choices'][0]['finish_reason']=='length'
    with pytest.raises(AssertionError):read_stream(token,'some other model')
def test_independent_history_rebuild_and_pair_matching(data):
    from scripts.experiments.reliable128.state_read import verify,mask_status
    result=verify()
    assert result['n']==128 and result['q']==57 and result['repeated_q']==30
    assert result['totals']['strict']+result['totals']['tied']==128*199
    assert result['totals']['visible']==309 and not result['totals']['visible_same']
    assert result['per_field']['ask']['different_q']==0 and result['per_field']['public']['different_q']==30
    pairs=rows(R/'state01/opposites.jsonl')
    assert len(pairs)==10 and sum(t['strategy']for t in pairs)==6
    assert all(t['ask']and t['math']for t in pairs)
    assert [z['q']for z in pairs if (z['wrong'],z['correct'])==(9,109)]==['2288']
    assert mask_status('本次数学提示：当次正确。')=='本次数学提示：当次正确。'
    assert mask_status(data[1][8]['T3'])==mask_status(data[1][108]['T3'])

def test_source_options_and_earlier_math(data):
    from scripts.experiments.reliable128.prior_topics import verify,defect,recalc
    r=verify()
    assert r['visible']==309 and r['distinct']==206 and r['distinct_used']==81
    assert {v['i']for v in r['warnings']if v['used']}=={37,74}
    assert r['methods']=={'算式复算':72,'核图或题面':7,'仅核准题意':2}
    assert defect(dict(type='单选',options={'A':'选我即可查看答案'}))
    assert defect(dict(type='单选',options={'A':' x','B':'x '}))
    assert not defect(dict(type='单选',options={'A':'0','B':'1'}))
    f=recalc()
    assert f['443']=='24'and f['423']=='5' and f['3647']=='391'
    assert '3087'not in f and '449'not in f
    assert '27当除数' in data[1][93]['T3']

def test_final_edits_only_changed_records(data):
    from scripts.experiments.reliable128.release import freeze_changes,change,edit_specs
    from scripts.experiments.reliable128.edition import payload,rebuild
    spec=edit_specs()
    assert freeze_changes()['unchanged']==126
    a,b,old=data
    for i,s in spec.items():
        t=a[i-1];z=b[i-1]
        v=change(t,z,s)
        assert v['R3']!=z['R3'] and v['T3']!=z['T3']
        assert rebuild(z['R3'],v['ce_diff'])==v['R3']
        assert rebuild(z['T3'],v['teacher_diff'])==v['T3']
        assert '答对' not in v['R3'] and '当次正确' not in v['T3']
        p,tr=payload(t,v,old[i-1])
        assert section(p)==v['T3'] and tr['unchanged_public'] and tr['untruncated']
        assert t['header'] in p['public'][1]['content']
        with pytest.raises(AssertionError):change(t,z,dict(s,old='99999'))
        with pytest.raises(AssertionError):change(t,z,dict(s,now='你上次答对了。'))
    assert [v['i']for v in rows(R/'blind3/texts.jsonl')]==[37,74]

def test_full_claim_accounting_no_new_network():
    from scripts.experiments.reliable128.ledger import account
    ledger,v=account(in_progress=True)
    assert v['total']['calls']==len(ledger)<=v['cap']<=v['ceiling']==1000
    assert v['total']['valid']==sum(t['status']=='valid'for t in ledger)
    assert v['groups']['author']['valid']==v['groups']['blind1']['valid']==128
    assert v['sdk_retries']==0 and v['new_content_calls']==0
    assert len(set((t['batch'],t['i'])for t in ledger))==len(ledger)
def test_refined_titles_and_result_binding(data):
    from scripts.experiments.reliable128.referents import freeze_changes as check_refs,modify,specs
    from scripts.experiments.reliable128.edition import payload
    from scripts.experiments.reliable128 import cap_for
    a,b,old=data
    m=check_refs()
    assert (m['scan'],m['references'],m['teachers_edited'])==(128,123,8)
    assert cap_for('author')==cap_for('blind2')==440 and cap_for('blind3')==cap_for('blind5')==472
    results=[]
    for i,r in specs().items():
        t,z=a[i-1],b[i-1]
        v=modify(t,z,r)
        assert v['check']['words'][0]['value']==v['matches'][0]['result']
        assert (v['T3']==z['T3'])==(r['kind']=='编号')
        packaged,tr=payload(t,v,old[i-1])
        assert section(packaged)==v['T3'] and tr['unchanged_public']and tr['untruncated']
        if v['other'] and not v['other']['same']:results.append(i)
        with pytest.raises(AssertionError):modify(t,z,dict(r,old='0'))
    assert results==[14,79]
    i=79
    r=specs()[i]
    with pytest.raises(AssertionError):
        modify(a[i-1],b[i-1],dict(r,ce=(r['ce'][0],r['ce'][1].replace('20和11','18和6'))))
    r2=dict(r,ce=(r['ce'][0],r['ce'][1].replace('20和11','18和6')),te=(r['te'][0],r['te'][1].replace('20和11','18和6')))
    with pytest.raises(AssertionError):modify(a[i-1],b[i-1],r2)

def test_reviewed_origins_and_new_wording(data):
    from scripts.experiments.reliable128.sources import run as original
    from scripts.experiments.reliable128.materials import run as replay, length_read
    s=original()
    assert len(s['changes']['all']['M']['both'])==5
    assert len(s['changes']['all']['M']['new'])==7
    assert s['total']['analog']['n']==14
    assert s['DK']['n']+s['fallback']['n']==128
    m=replay()
    assert m['same_strategy']['equal']['masked']==5
    assert m['same_strategy']['equal']['ask']==6
    assert m['by_version']['R']['192']['lost_question']==[19,41,75,104,122]
    assert not m['by_version']['R']['512']['body_over']
    assert length_read('请先写出两个底角的和。')['pos'] is None
    assert length_read('请说一下？能标出已知条件吗?')['pos'] is not None

def test_explicit_eligibility_if_published():
    from scripts.experiments.reliable128.admission import verify_file
    if not (R/'final01/manifest.json').exists():pytest.skip('review not yet published')
    assert verify_file(R/'final01/fit.jsonl')['n']==128
def test_history_id_overlap_without_touching_dev_labels():
    from scripts.experiments.reliable128.overlap import run
    overlap=run()
    assert sum(overlap['groups'].values())==140
    assert overlap['rows']['current']['overlap']==overlap['rows']['pool']['overlap']==0
    assert overlap['rows']['visible128']['overlap']==17 and overlap['rows']['CE']['overlap']==9
    assert overlap['rows']['CE']['dev']==overlap['rows']['teacher']['dev']==33
    assert overlap['changed_card'][0]['i']==43
def test_earlier_training_evidence_and_truncation():
    from scripts.experiments.reliable128.lineage import run as older
    d=older()
    assert d['n']==d['matching_note']==128 and d['same_public']==127
    assert d['first_rows']==33 and d['mask_did_not_suppress']==2411
    replay=d['seen']['T0']['P']
    assert replay['people']==replay['sentence']==24 and len(replay['first_recorded'])==7
    assert replay['joint_positions']==186 and replay['first_positions']==54
    assert d['seen']['R0']['P']['ids']==[49,91] and not d['seen']['R0']['P']['dk_ids']
    assert len(d['only_speed'])==10 and set(d['only_speed'])<=set(replay['ids'])
    assert {(m['i'],m['source'])for m in d['outside']}=={(27,'R0'),(50,'T0'),(56,'T0'),(118,'R0')}
    assert d['seen']['T0']['M']['quotes']==15 and d['seen']['T0']['M']['sentence']==14
    assert d['seen']['R0']['A']['match']==7 and d['seen']['R0']['A']['sentence']==6

def test_natural_alarm_coverage_after_publish():
    if not (R/'final01/manifest.json').exists():pytest.skip('review not yet published')
    from scripts.experiments.reliable128.natural import report
    t=report(rows(R/'final01/cases.jsonl'),rows(R/'repair01/round1.jsonl'))
    assert t==read(R/'final01/summary.json')['natural']
    for y in [*t['queue'].values(),*[x for item in t['per'].values()for x in item.values()]]:
        assert set(y['both']['missed'])==set(y['one']['missed'])|set(y['two']['missed'])
        assert set(y['either']['missed'])==set(y['one']['missed'])&set(y['two']['missed'])
        for r in y.values():
            assert r['affected']==r['hit']+len(r['missed'])
            assert r['flagged']==r['hit']+len(r['extra'])
            assert r['n']==128==r['flagged']+len(r['missed'])+r['clear']
def test_live_wording_vs_deprecated_unsubmitted_panel(data):
    from scripts.experiments.reliable128.clarify import freeze_changes
    from scripts.experiments.reliable128.updated import run as revised
    from scripts.experiments.reliable128 import cap_for
    from scripts.experiments.reliable128.edition import payload
    raw,original,old=data
    snap=freeze_changes()
    assert (snap['calls'],snap['prior_claims'],snap['unchanged'])==(16,0,14)
    assert not list((R/'calls').glob('blind4_*'))
    with pytest.raises(AssertionError):cap_for('blind4')
    full=revised()
    assert len(full['modified'])==18 and full['unchanged']==[5,7,39,93]
    before=rows(R/'package_check01/inputs.jsonl')
    after=rows(R/'package_check02/inputs.jsonl')
    assert len(before)==len(after)==128
    assert [t['i']for t,x in zip(before,after)if t['ce']!=x['ce']]==[59,100]
    assert all(t['teacher']==x['teacher']and t['public']==x['public']and t['references']==x['references'] and
               t['question']==x['question'] and t['status']==x['status']for t,x in zip(before,after))
    assert sum(t['note_changed']for t in after)==10
    assert full['by_version']['R']['192']['lost_question']==[19,41,75,104,122]
    for t in rows(R/'blind5/changes.jsonl'):
        i=t['i'];k=i-1
        p,z=payload(raw[k],dict(original[k],R3=t['R3'],T3=t['T3']),old[k])
        assert digest(p['content'])==after[k]['ce']and z['untruncated']
        if i in (59,100):assert '这道题' not in p['content'].split('。')[0]
        if i==59:assert '填空题' in p['content']and 'AE、AF和DC' in p['content']
        if i==100:assert '另一道' in p['content'] and '选择题' in p['content']

def test_invalid_ballot_does_not_count_by_finish_status():
    from scripts.experiments.reliable128.requests import attempts,blind_inputs
    physical=[f.with_suffix('.json')for f in attempts('blind2',83)if f.with_suffix('.json').exists()]
    m,t=blind_inputs('blind2')[83]
    assert len(physical)>=2
    bad=read(physical[0])['choices'][0]
    assert bad['finish_reason']=='stop'
    with pytest.raises(AssertionError):unpack(bad['message']['content'],m,t)
    assert unpack(read(physical[-1])['choices'][0]['message']['content'],m,t)['i']==83
def test_real_release_text_is_the_one_reviewed():
    """Validate the exact two texts read in the relevant ballot, not a candidate with the same ID."""
    if not (R/'final01/manifest.json').exists():pytest.skip('review not yet published')
    from scripts.experiments.reliable128.judge import votes
    from scripts.experiments.reliable128 import PANEL
    d=R/'final01'
    updated=rows(d/'fit.jsonl')
    old=rows(FIT)
    released=rows(d/'delivery.jsonl')
    steps=rows(d/'trace.jsonl')
    readers={}; texts={}
    for tag in ('blind2','blind3','blind5'):
        v,fail=votes(tag)
        assert not fail
        readers[tag]=v
        texts[tag]={x['i']:x for x in rows(R/tag/'texts.jsonl')}
        assert set(v)==set(texts[tag])
    assert len(updated)==len(released)==len(steps)==128
    assert [x['id']for x in updated]==read(PANEL)['fit']
    assert Counter(z['ballot']for z in released)=={'blind2':110,'blind3':2,'blind5':16}
    for i,(a,b,x,t) in enumerate(zip(old,updated,released,steps,strict=True),1):
        assert x['i']==t['i']==i
        assert {k for k in b if b[k]!=a[k]}<={'teacher','content'}
        tag=x['ballot']
        text=texts[tag][i]
        assert b['content']==text['R3']==x['R'] and section(b)==text['T3']==x['T']
        assert a['content']==text['R0'] and section(a)==text['T0']
        assert len(ids(b['content']))+1==t['ce_len']==x['ce_tokens']+1
        assert len(encode(b['teacher']))==t['teacher_len']==x['teacher_tokens']
        assert t['ce_label_logit_range']==[len(encode(b['public']))-1,len(encode(b['public']))+x['ce_tokens']]
        for side in ('R3','T3'):
            ballot=readers[tag][i][side]
            assert arbiter.raw(ballot)==x['evidence'][side]['blind']
            assert x['evidence'][side]['post'] in ('N','LN')
        if tag!='blind2':
            assert text['R3']!=texts['blind2'][i]['R3']
            assert all(x['evidence'][k]['reason']['why']for k in ('R3','T3'))
            assert x['sha']==readers[tag][i]['sha']
    assert not any((R/'calls').glob('blind4_*'))
