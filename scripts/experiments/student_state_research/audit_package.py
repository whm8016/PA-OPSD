"""Independently reconcile the release against the original splits and verify all historical joins."""
from common import *
from collections import Counter,defaultdict
import subprocess,importlib.util
def run(out,package='handoff03'):
    src=source(package);home=src/'release'
    test=ROOT/'tests/student_state_research/test_release.py'
    paths=[a/(z+'.jsonl') for a in (SRC/'inventory01',SRC/'replica01') for z in ('samples','labels','events')]
    for p in paths:checkfile(p,read(source('lock01')/'inputs.json')[str(p.relative_to(ROOT))])
    sign(out,[*paths,test,src/'seal.json',home/'manifest.json',BASE/'routes01/items.jsonl'])
    group=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(test),str(home)],capture_output=True,encoding='utf8')
    (out/'unittest.log').write_text(group.stdout+group.stderr,encoding='utf8')
    assert group.returncode==0,group.stderr
    ntests=int(re.search(r'Ran (\d+) tests',group.stderr).group(1))
    assert ntests>=8
    spec=importlib.util.spec_from_file_location('isolated',home/'lookup.py')
    api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    obj=api.Store(home)
    catalog={z['q']:z for z in rows(BASE/'routes01/items.jsonl')}
    nofields={'answer','analysis','gold','label','diagnosis','values','value','outcome','q_next','y','next_i','next_q','donor','teacher','solution','split','fold','scope_train'}
    def safe(z):
        if isinstance(z,dict):
            assert not nofields.intersection(z)
            for v in z.values():safe(v)
        elif isinstance(z,list):
            for v in z:safe(v)
    codes=read(home/'skills.json')
    idx=codes['order']
    for q,record in obj.items.items():
        a=catalog[q]
        assert record['paths']==a['paths'] and record['leaves']==a['leaves']
        assert hashlib.sha256(a['stem'].encode('utf8')).hexdigest()==record['evidence']['stem_sha256']
        if record['math']:
            for r in record['math']['strategies']:
                assert r['q']==''.join('1' if k in r['steps'] else '0' for k in idx)
        else:assert record['unknown_codes']=='?'*len(idx)
        safe(record)
    def combine(name):return [x for p in paths if p.stem==name for x in rows(p)]
    raw=combine('samples');events=combine('events');labels=combine('labels')
    checks=[];tot=Counter();canary=[]
    for u,person in enumerate(raw,1):
        sid=person['id'];q=person['current'];cut=person['time'];args=(sid,q,cut)
        state=obj.get_state(*args);safe(state)
        view=obj.facts(*args)
        assert set(view)=={'overall','recent3'}
        for k,item in view.items():
            assert set(item).isdisjoint({'support_i','counter_i','first_time','last_time','q','sample_id','i'})
            assert all(state['channels'][k][field]==value for field,value in item.items())
        st=(u-1)*199;hist=[];strict={}
        for i in range(st,st+199):
            e=events[i];label=labels[i]
            assert e['u']==u and label['i']==e['i']==i
            row=dict(sample_id=sid,i=i,q=e['q'],t=e['t'],pos=e['pos'],correct=label['y'])
            if e['t']<cut:strict[i]=row
            else:row.update(q='unknown_future',correct=1-label['y'])
            hist.append(row)
        # The prefix is reconstructed even with scrambled input order, changed ties, unknown future IDs.
        hist.append(dict(sample_id=sid,t='2099-01-01T00:00:00',correct='hidden',q='X'))
        assert obj.replay(*args,hist[::-1])==state
        assert state['prefix_size']==len(strict)==len(state['evidence'])
        for e in state['evidence']:
            a=strict[e['i']]
            assert all(a[k]==e[k] for k in ('i','t','q','pos','correct')) and e['t']<cut
        first=[i for i in strict if events[i]['first']]
        current=obj.items[q];cc=current['cluster']
        for key,v in state['channels'].items():
            ids=v['support_i']+v['counter_i']
            assert len(set(ids))==len(ids)==v['n_events']
            assert all(strict[i]['correct']==int(i in v['support_i']) for i in ids)
            assert (v['missing_reason'] is None)==bool(ids)
            assert len({events[i]['t'] for i in ids})==v['n_batches']
            if key in api.CHANNELS:
                matched=[]
                recent=sorted({events[i]['t'] for i in first})[-3:]
                for i in strict:
                    e=events[i];h=e['q'];item=obj.items[h]
                    same=item['cluster']==cc
                    if key=='same_question':ok=h==q
                    elif key=='same_cluster':ok=same
                    elif key=='overall':ok=e['first']
                    elif key=='recent3':ok=e['first'] and e['t'] in recent
                    elif same or not e['first']:continue
                    elif key in ['full_path','subject_path']:
                        ok=any(p in catalog[q]['paths'] and (key=='full_path' or p.partition(' > ')[0] in CONTENT) for p in catalog[h]['paths'])
                    else:
                        x,y=item['math'],current['math']
                        ok=bool(x and y and x['op']==y['op'])
                        if ok:
                            conditions=x['condition']==y['condition']
                            known=bool(x['goal_key'] and y['goal_key'])
                            roles=x['goal_key']==y['goal_key']
                            transfer=x['context_group']!=y['context_group'] and '其他' not in [x['context_group'],y['context_group']]
                            ok={'operation':True,'same_condition':conditions,'different_condition':not conditions,
                                'same_role':known and roles,'different_role':known and not roles,'same_condition_role':known and roles and conditions,
                                'transfer':known and roles and transfer,'strict_transfer':known and roles and transfer and conditions}[key]
                    if ok:matched.append(i)
                assert set(ids)==set(matched),(u,key)
                assert set(ids)=={r['i'] for r in state['evidence'] if key in r['relations']}
                assert v['n_questions']==len({events[j]['q'] for j in matched})
                assert v['n_clusters']==len({obj.items[events[j]['q']]['cluster'] for j in matched})
                assert v['first_time']==min((events[j]['t'] for j in matched),default=None)
                assert v['last_time']==max((events[j]['t'] for j in matched),default=None)
                assert v['n_correct']==len(v['support_i']) and v['n_missed']==len(v['counter_i'])
                assert v['version']==api.VERSION and v['visible']=='own_strictly_before_cutoff'
                if ids:
                    assert abs(sum(labels[j]['y'] for j in matched)/len(matched)-v['event_correct_rate'])<1.e-12
                    if v['n_batches']>1:
                        groups=defaultdict(list)
                        for j in matched:groups[events[j]['t']].append(labels[j]['y'])
                        z=np.array([np.mean(k0) for k0 in groups.values()])
                        leave=[np.delete(z,k0).mean() for k0 in range(len(z))]
                        assert np.allclose(v['uncertainty']['range'],[min(leave),max(leave)],atol=1.e-12,rtol=0)
                else:assert v['event_correct_rate'] is None
                if v['n_batches']<2:assert v['uncertainty']['range'] is None
            if ids:
                batch=defaultdict(list)
                for i in ids:batch[events[i]['t']].append(labels[i]['y'])
                assert abs(sum(sum(v0)/len(v0) for v0 in batch.values())/len(batch)-v['batch_correct_rate'])<1e-12
            tot['channel_rows']+=1;tot['references']+=len(ids)
        for event in state['evidence']:
            if 'strict_transfer' in event['relations']:canary.append(dict(u=u,q=q,prior=event['q'],i=event['i']))
        checks.append(dict(u=u,n=len(strict),fractional='.' in cut,excluded=199-len(strict)))
    lines(out/'samples.jsonl',checks)
    summary=dict(**tot,states=len(checks),prefix_events=sum(v['n'] for v in checks),current_subseconds=sum(v['fractional'] for v in checks),
       excluded=sum(v['excluded'] for v in checks),canary=canary,unit_tests=ntests,independent_channels=len(api.CHANNELS),all_queries_equal=True,release=sha(home/'manifest.json'))
    save(out/'verified.json',summary);print(summary)
