"""Bind frozen lane-one structures to the already fixed Harness facts without exposing joins."""
from .common import *
from .deploy import audited
import importlib.util
from collections import Counter,defaultdict
PACKAGE=BASE/'student_state_research/20261218_r1'
SEAL='ca60ec9519b6441bbb3e883d16cd654b120942e6273b744f94deaa7d7ab2e24b'
PLAN='新版状态接入约定.md'
def external(stage,key):
    d=PACKAGE/stage
    status=read(d/'status.json')
    assert status['status']=='done' and sha(d/key)==status['files'][key]['sha256']
    return d/key

def opened():
    d=PACKAGE/'handoff03/release'
    z=read(external('handoff03','seal.json'));audit=read(external('handoff_verify02','verified.json'))
    assert z['manifest']==audit['release']==sha(d/'manifest.json')==SEAL and audit['all_queries_equal']
    assert read(d/'manifest.json')['sha256']==z['files']
    for f,h in z['files'].items():assert sha(d/f)==h and Path(f).name==f
    assert sha(d/'lookup.py')=='02ab0b2c5d7be232b940a658c06d38a59b30f1c3f922b6a9ff797242cc49fb6b'
    spec=importlib.util.spec_from_file_location('released_lookup',d/'lookup.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
    assert lib.TASK=='current_error' and lib.VERSION=='lt-state-20261218.2'
    return lib,lib.Store(d)

def local(events,base):
    vals=defaultdict(list)
    for x in events:
        assert x['first'] and x['correct'] in (0,1)
        vals[x['t']].append(x)
    times=sorted(vals)[-5:]
    total=sum(sum(x['correct'] for x in vals[t])/len(vals[t]) for t in times)
    score=(2*base+total)/(2+len(times))
    return dict(n=len(times),score=score,route='A' if score>=.75 else 'B',events=[r['i'] for t in times for r in vals[t]])

def parse_visible(content,evidence):
    prefix,tail=content.split('\n学情记录\n',1);head=prefix.splitlines()
    assert head[0]=='当前题' and head[1].startswith('[')
    history=json.loads(tail.split('\n预测诊断：')[0])['可引用历史']
    visible=set()
    for text in history:
        lines=text.splitlines();q=lines[0][1:-1];t=lines[-2].split('时间: ')[-1];result=lines[-1]
        assert lines[0]=='['+q+']' and result in ('结果: 正确','结果: 错误')
        ids=[x['i'] for x in evidence if x['q']==q and x['t']==t and x['correct']==int(result=='结果: 正确')]
        assert ids,(q,t,result)
        visible.update(ids)
    return head[1][1:-1],head[-2].split('时间: ')[-1],visible

def run(out,bridge_ok,demos,screen):
    lib,db=opened()
    bridge=read(use(bridge_ok,'verified.json'))['bridge']
    b=read(use(bridge,'info.json'))
    dep=b['deploy'];primary=read(use(dep,'info.json'))
    dev=rows(use(dep,'samples.jsonl'));states=rows(use(bridge,'states.jsonl'))
    docs={x['idx']:x for x in rows(use(dep,'public.jsonl'))}
    assert len(dev)==len(states)==len(docs)==140
    fit={x['idx']:x['public'] for x in rows(use(demos,'tasks.jsonl'))}
    val={x['idx']:x['prompts']['continue'] for x in rows(use(screen,'tasks.jsonl'))}
    roles=rows(use(primary['split'],'samples.jsonl'))
    assert len(fit)==32 and len(val)==22 and not set(fit)&set(val)
    people=rows(audited('people.jsonl'));all0=rows(audited('events.jsonl'));ys=rows(audited('outcomes_A.jsonl'))
    assert len(all0)==len(ys)==199*len(people)
    tests=[];records=[]
    def check(x,src,prompt0,old=None):
        u=x['u'];person=people[u-1];sid=person['sample_id'];q=x['q'];t=person['t']
        assert person['q']==q and person['u']==u
        if old:
            assert (sid,q,t)==(old['sample_id'],old['current_question_id'],old['cutoff'])
        else:assert x['id']==sid
        args=(sid,q,t);hist=[]
        for j in range(199*(u-1),199*u):
            e,y=all0[j],ys[j]
            assert e['u']==u and e['i']==y['i']==j and e['t']==y['reveal']
            hist.append(dict(sample_id=sid,i=j,pos=e['pos'],q=e['q'],t=e['t'],correct=1-y['miss'] if e['t']<t else None))
        z=db.replay(*args,hist,task=lib.TASK,version=lib.VERSION)
        ev=z['evidence'];ptr={r['i']:r for r in ev}
        assert all(r['t']<t for r in ev) and z['prefix_size']==sum(r['t']<t for r in hist)
        item=db.get_item(q);assert item['question_id']==q
        q0,t0,shown=parse_visible(prompt0['messages'][1]['content'],ev)
        assert q0==q and t0==t and prompt0['ids']==prompt(prompt0['messages'])
        baseline=None;routes={}
        if old:
            assert shown=={j for h in old['history_card'] for j in h['events']}
            for h in old['evidence']:
                r=ptr[h['i']]
                assert r['first'] and (r['q'],r['t'],r['correct'])==(h['q'],h['time'],h['observed'])
            baseline=old['overall']
            routes=x['routes']
            assert routes['T']==local([],baseline)['route'] and routes['J']==('A' if old['opening']=='ask' else 'B')
        channels={}
        for key in ('full_path','operation','same_condition','same_role','same_condition_role','different_condition','transfer','strict_transfer'):
            h=z['channels'][key];j0=set(h['support_i']+h['counter_i'])
            assert j0=={r['i'] for r in ev if key in r['relations']} and len(j0)==h['n_events']
            hits=sorted(j0&shown);assert all(db.resolve(*args,j,key)==ptr[j] for j in hits)
            own=[ptr[j] for j in sorted(j0)]
            assert all(r['t']<t and r['first'] and r['cluster']!=item['cluster'] for r in own)
            result=dict(n=len(j0),visible=hits,unknown=h['missing_reason'],events=sorted(j0),
                correct=h['n_correct'],mixed=0<h['n_correct']<len(j0),leave_batch=h['uncertainty']['range'])
            if old and key in ('operation','same_condition_role'):
                result.update(bounded=local([ptr[j] for j in hits],baseline),all_prefix=local(own,baseline))
                assert hits or result['bounded']['route']==routes['T']
            channels[key]=result
        label=item['math']
        assert all(z['unsupported'][key] is None for key in ('individual_cause','step_mastery','future_error_probability'))
        return dict(idx=x['idx'],q=q,u=u,id=sid,role=src,cutoff=t,prefix=len(ev),card_ids=sorted(shown),
            coded=bool(label),struct={k:label[k] for k in ('op','relation','condition','goal_key')} if label else None,
            channels=channels,prior=baseline,routes=routes,legacy=bool(x.get('math')) if old else None,
            image=item['has_image'],same_q=len([r for r in ev if r['q']==q]),input_sha=hashstr(json.dumps(prompt0['ids'])))
    for x,a in zip(dev,states,strict=True):
        i=x['idx'];pub=docs[i]['prompts']
        row=check(x,'dev',pub['H'],a)
        for k in ('A','B','F'):
            q,t,hits=parse_visible(pub[k]['messages'][1]['content'],db.get_state(row['id'],x['q'],row['cutoff'])['evidence'])
            assert sorted(hits)==row['card_ids'] and q==x['q'] and t==row['cutoff']
        records.append(row)
    for x in roles:
        if x['role']!='replay_only':
            records.append(check(x,x['role'],(fit|val)[x['idx']]))
    assert len(records)==len({x['id'] for x in records})==194
    first=records[0];a=[first['id'],first['q'],first['cutoff'],lib.TASK,lib.VERSION]
    for i in range(5):
        args=a.copy();args[i]+='_mismatch'
        try:db.get_state(*args)
        except lib.StateError:tests.append(i)
        else:raise AssertionError(i)
    summaries={}
    for group in ('dev','fit','validation'):
        s=[x for x in records if x['role']==group]
        r=dict(n=len(s),coded=sum(x['coded'] for x in s),prefix=sum(x['prefix'] for x in s),
               cards=sum(len(x['card_ids']) for x in s),math={})
        if group=='dev':
            r.update(legacy=sum(x['legacy'] for x in s),common=sum(x['coded'] and x['legacy'] for x in s))
        for key in first['channels']:
            pairs=[(x,x['channels'][key]) for x in s]
            vals=dict(any_match=sum(v['n']>0 for x,v in pairs),shown=sum(bool(v['visible']) for x,v in pairs),
                mixed=sum(v['mixed'] for x,v in pairs),events=sum(v['n'] for x,v in pairs),
                visible_events=sum(len(v['visible']) for x,v in pairs))
            if group=='dev' and 'bounded' in pairs[0][1]:
                for scope in ('bounded','all_prefix'):
                    for code in ['T','J']:
                        vals[scope+'_'+code]=sum(v[scope]['route']!=x['routes'][code] for x,v in pairs)
                vals['difference']=sum(v['bounded']['route']!=v['all_prefix']['route'] for x,v in pairs)
            r['math'][key]=vals
        summaries[group]=r
        print(group,r['n'],r['coded'],r['math']['operation'],r['math']['same_condition_role'])
    assert summaries['dev']['prefix']==27659
    lines(out/'samples.jsonl',records)
    write(out/'report.json',summaries)
    write(out/'info.json',dict(seal=SEAL,version=lib.VERSION,bridge=bridge,deploy=dep,demos=demos,screen=screen,n=194,
                  tests=tests,plan=sha(ROOT/PLAN),api=0,steps=0,failed_keys=0))
