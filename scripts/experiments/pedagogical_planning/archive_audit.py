"""Independent copy/hash pass over both result trees. Only read sealed ledgers, never open a client."""
import math
from fractions import Fraction
from .common import *
def verify_contrasts(out,nested):
    """Recompute all planned overall-score bounds from slots using scalar arithmetic."""
    scores={t['slot']:t for t in rows(pin('decision_score01','samples.jsonl'))}
    assigned=rows(pin('decision_paired01','samples.jsonl'))
    used=[]
    for x,y in zip(frozen(),assigned,strict=True):
        for key in ('choice','u','q','cluster','strict'):
            assert x[key]==y[key]
        for arm,slot in y['slots'].items():
            z=scores[slot]
            assert z['id']==x['id'] and z['arm']==arm and z['scores']==y['values'][arm]
            used.append(slot)
    assert len(assigned)==140 and sorted(used)==list(range(1,421))
    nested['slots']=len(used)
    results=[]
    for name,g in groups(assigned).items():
        table=load(pin('decision_paired01',name+'.json'))
        for base in ['original','total','other','ask','hint']:
            lows=[];highs=[]
            for t in g:
                j=t['slots'][t['choice']['own']];k=t['slots'][t['choice'].get(base,base)]
                a=scores[j]['scores'];b=scores[k]['scores']
                lows.append(0 if j==k else (a or {'overall_score':1})['overall_score']-(b or {'overall_score':5})['overall_score'])
                highs.append(0 if j==k else (a or {'overall_score':5})['overall_score']-(b or {'overall_score':1})['overall_score'])
            lo,hi=Fraction(sum(lows),len(g)),Fraction(sum(highs),len(g))
            s=table['deltas']['own-'+base]['stats']['overall_score']
            assert abs(float(lo)-s['lower'])<1e-12 and abs(float(hi)-s['upper'])<1e-12
            results.append(dict(group=name,contrast=base,n=len(g),low=str(lo),high=str(hi)))
    nested['contrast_bounds']=len(results)
    dump(out/'contrasts.jsonl',results)

def verify_feedback(folder,record,nested):
    """Use only released material to rederive enrollment, contrasts and winners."""
    assert sha(folder/'manifest.json')==record['manifest']
    m=load(folder/'manifest.json')
    assert m['train_only'] and (m['people'],m['conditions'],m['unique_prompts'])==(8,96,36)
    assert m['release']==load(pin(record['package'],root=NEW))['release']
    assert m['protocol']==sha(NEW/'中文选项约定.md') and m['tokenizer']==sha(TOKENIZER)
    assert m['api']==m['updates']==0 and m['files']==record['files']
    for f,h in m['files'].items():
        assert sha(folder/f)==h
        nested['feedback']+=1
    prompts=rows(folder/'prompts.jsonl'); measured=rows(folder/'audit_only.jsonl')
    by={x['code']:x for x in prompts}
    assert len(by)==len(prompts)==len(measured)==96
    assert len({tuple(x['ids']) for x in prompts})==36
    assert [x['code'] for x in measured]==list(by)
    assert len({(x['student'],x['view'],x['condition']) for x in measured if x['train']})==96
    assert set(Counter(x['student'] for x in measured).values())=={12}
    counts=Counter()
    for x,z in zip(prompts,measured,strict=True):
        assert set(x)=={'code','messages','ids','alternatives'}
        assert z['condition']=='own' or z['visible'] is None
        for kind in ('short','long'):
            options=x['alternatives'][kind]
            assert set(options)==set('PRBN') and len({len(v) for v in options.values()})==1
            assert all(v[-1]==151645 for v in options.values())
            for r in [z[kind],z[kind]['no_eos']]:
                assert set(r['all'])==set(options) and all(math.isfinite(w) for w in r['all'].values())
                assert r['winner']==max(r['all'],key=r['all'].get) and not r['tied']
            if z['condition']=='own':
                counts[kind]+=z[kind]['winner']=={None:'N',0:'R',1:'P'}[z['visible']]
    assert counts==record['matches']
    pairs=rows(folder/'pair_index.jsonl')
    assert len(pairs)==4 and {r['view'] for r in pairs}=={'base','swap','order','words'}
    for r in pairs:
        a,b,c,d=[by[k]['ids'] for k in [r['positive'],r['negative'],*r['masked']]]
        delta=[i for i,values in enumerate(zip(a,b,c,d,strict=True)) if len(set(values))>1]
        assert c==d and delta==[r['token_index']] and (a[delta[0]],b[delta[0]])==(32664,28726)
        nested['train_pairs']+=1

def verify_previous(nested):
    pilot=load(F/'pilot_lock01.json')
    assert pilot['n']==24 and pilot['api']==0
    for key,path in [('blind','pilot_blind01/samples.jsonl'),('codes','pilot_codes01.txt'),
                     ('reasons','pilot_reasons01.jsonl'),('plan','动作控制约定.md')]:
        assert sha(F/path)==pilot[key],key
        nested['pilot_seal']+=1
    for side,trial,check,n,ah in [('pilot','teach_smoke03','teach_check03',12,8),
                                  ('dev','teach_full01','teach_check_full01',140,88)]:
        rec=load(F/trial/'returned.json')
        cert=load(legacy(check,'verified.json'))
        blind=F/(side+'_blind01'); reveal=F/(side+'_read01')
        assert cert['pass'] and cert['sha']==rec['archive']==sha(F/trial/'return.tar')
        assert load(blind/'config.json')['archive']==cert['sha']
        for path,h in rec['files'].items():
            assert sha(F/trial/path)==h
            nested['previous_results']+=1
        cfg=load(reveal/'config.json')
        assert cfg['key']==sha(blind/'key.jsonl') and cfg['code']==sha(F/(side+'_codes01.txt'))
        assert len(rows(blind/'samples.jsonl'))==n*2
        counts=Counter(x['ask']+x['hint'] for x in rows(reveal/'samples.jsonl'))
        assert sum(counts.values())==n and counts['AH']==ah and counts==load(reveal/'counts.json')['joint']
        nested['previous_pairs']+=n

def run(out,*required):
    checks=[];commands=[];totals=Counter();nested=Counter()
    verify_previous(nested)
    verify_contrasts(out,nested)
    manual=[]
    for tag,key,which in [('decision_devlock01','files','decision_devbook01'),
                          ('decision_oldlock01','files','decision_oldbook01'),
                          ('decision_history01','files','decision_histbook01'),
                          ('decision_references01','hashes','decision_refbook01')]:
        for f,h in load(pin(tag))[key].items():
            assert sha(F/which/f)==h,(which,f)
            manual.append(dict(source=tag,book=which,file=f,sha=h))
    for tag in ['seal01','struct_seal01','spoken01']:
        cert=load(pin(tag,root=NEW))
        files={a+'.txt':h for a,h in cert['hashes'].items()} if tag=='spoken01' else {'labels.txt':cert['labels']}
        for f,h in files.items():
            assert sha(NEW/cert['book']/f)==h
            manual.append(dict(source=tag,book=cert['book'],file=f,sha=h))
    dump(out/'manual.jsonl',manual)
    for root,name in [(F,'old'),(NEW,'new')]:
        for f in sorted(root.iterdir()):
            if not (f/'status.json').is_file() or f==out:continue
            spec=load(f/'status.json')
            if name=='old' and not f.name.startswith('decision_'):continue
            if name=='old' and f.name in {x['book'] for x in manual}:continue
            assert spec['status'] in ('done','failed'),(f,spec['status'])
            for path,expected in spec['files'].items():
                assert sha(f/path)==expected,(path,f)
            cmd=load(f/'config.json')
            for path,expected in cmd['hashes'].items():
                assert sha(f/'code'/path)==expected,(path,f)
            if (f/'verified.json').exists():
                v=load(f/'verified.json')
                if name=='new':assert v.get('api',0)==v.get('updates',0)==0
                if 'archive' in v and (f/'return.tar').is_file():
                    assert sha(f/'return.tar')==v['archive']
                    for p,z in v['hashes'].items():
                        assert sha(f/p)==z
                        nested['remote_results']+=1
                    if (f/'payload/spec.json').exists():
                        h=load(f/'payload/spec.json')
                        assert sha(f/'payload/spec.json')==v['spec']
                        for p,z in h['files'].items():
                            assert sha(f/'payload'/p)==z
                            nested['remote_inputs']+=1
                if 'template' in v and (f/'code/casebook.html').is_file():
                    assert sha(f/'code/casebook.html')==v['template']
                    nested['page']+=1
                if cmd['module']=='focus_view':
                    assert sha(f/'code/focus_board.html')==v['layout']
                    assert sha(f/'教学第一步.html')==v['file']
                    nested['focus_page']+=1
                if cmd['module'] in ('package_service','focus_pack'):
                    assert sha(f/'delivery/manifest.json')==v['sha']
                    for p,z in v['files'].items():
                        assert sha(f/'delivery'/p)==z
                        nested['client' if cmd['module']=='package_service' else 'focus_client']+=1
                if cmd['module']=='feedback_handoff':
                    verify_feedback(f/'delivery',v,nested)
            run=' '.join([name,cmd['module'],f.name]+cmd['args'])
            commands.append((cmd['started'],spec['status'],run))
            totals[(name,spec['status'])]+=1
            checks.append(dict(name=f.name,root=name,stage=spec['status'],n=len(spec['files']),code=len(cmd['hashes']),
                       sha=sha(f/'status.json'),command=run))
    for f in required:pin(f,root=NEW)
    legacy_truth=load(pin('decision_score01'))
    assert legacy_truth['valid']==legacy_truth['replayed']==415 and legacy_truth['missing']==5
    assert legacy_truth['attempts']==legacy_truth['calls']==420 and legacy_truth['retries']==0
    assert legacy_truth['upstream']==SOURCE_ID
    for p,z in legacy_truth['files'].items():
        assert sha(SLOTS/p)==z
        nested['scoring']+=1
    assert load(pin('decision_paired01'))
    assert load(pin('decision_accept01'))['diag']['correct']==111
    assert load(pin('decision_events01'))['total_cards']==364
    hand=load(pin('handoff01',root=NEW));folder=NEW/'handoff01/delivery'
    assert hand['manifest']==sha(folder/'manifest.json')
    for path,expected in load(folder/'manifest.json')['files'].items():
        assert sha(folder/path)==expected
        nested['handoff']+=1
    assert len(frozen())==140
    dump(out/'samples.jsonl',checks)
    t=['# 阶段记录','','下列为已完成和失败的历史命令。命令头为 python -B -X utf8 -m scripts.experiments.pedagogical_planning。原目录禁止重复执行。评分额度已经耗尽。','','|启动时间|状态|参数|','|---|---|---|']
    t.extend(f'|{when[11:19]}|{status}|\x60{command}\x60|' for when,status,command in sorted(commands))
    text(out/'阶段记录.md','\n'.join(t)+'\n')
    y=dict(status={a+'_'+b:n for (a,b),n in totals.items()},stages=len(checks),hashes=sum(v['n']+v['code'] for v in checks),
       manual=len(manual),nested=nested,api=0,updates=0,required=required,original_scoring=sha(pin('decision_score01')),free_D=shutil.disk_usage(PROJECT).free)
    write(out/'verified.json',y);print(y)
