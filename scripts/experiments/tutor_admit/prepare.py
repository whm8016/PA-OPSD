"""Lock inputs and trace each allocation back to the actual generation before an update."""
from .probe import *
from .bank import pool,valid,make
from .assess import SYSTEM
from ..tutor_repair.task import REF as refs
def records(src):
    done=read(src/'done.json');config=read(src/'config.json')
    assert digest(src/'jobs.jsonl')==config['inputs'] and digest(src/'answers.jsonl')==done['sha']
    assert config['model']=='deepseek-v4-flash' and config['url']=='https://myai.bupt.edu.cn/llm-gw/v1'
    jobs={t['k']:t for t in rows(src/'jobs.jsonl')};ans=rows(src/'answers.jsonl')
    assert len(jobs)==len(ans)==config['n']
    for x in ans:
        if x['ok']:
            r=read(src/'records'/x['source'])
            assert r['ok'] and r['k']==x['k'] and json.loads(r['content'])==x['value']
        yield x['k'],jobs[x['k']],x.get('value')
def lock(o,rev):
    b=o.parent;o.mkdir()
    ts=pool();ds=rows(PRE/'panel01/dev.jsonl');tok=Tokenizer.from_file(str(TOK))
    examples={k:(j,v) for name in ['demo02','demo03'] for k,j,v in records(b/name)}
    scores={k:(j,v) for k,j,v in records(b/rev)}
    assert len(examples)==79 and set(scores)=={i for i,(j,v) in examples.items() if v}
    accept=[];why=Counter()
    for t in ts:
        i=t['i'];j,v=examples[i];assert j==make(t)
        reason='no_demo'
        if v:
            valid(v,j)
            h=v['history'];a=v['hint'];text=h+a
            r,y=scores[i]
            u=elements(t)
            assert r['messages'][0]['content']==SYSTEM and json.loads(r['messages'][1]['content'])==dict(当前题=u[0],可见历史=u[1:],导师原文=text)
            reason='no_review' if not y else ''.join(y['errors'])
            if not reason:
                enc=lambda x:tok.encode(x,add_special_tokens=False).ids
                oid,=refs.findall(h)
                bare='小同学，之前的['+oid+']你做'+('对' if oid in facts(t)[1] else '错')+'了。'
                E=enc(h);B=enc(bare);step=enc(text)+[151645]
                if len(step)>160:reason='long'
                elif step[:len(E)]!=E or tok.decode(step)!=text:reason='boundary'
                else:
                    reason='eligible'
                    accept.append(dict(t,history=h,hint=a,step=step,bare=bare,B=B,E=E,prefix=[],boundary=len(E)))
        why[reason]+=1
        add(o/'audit.jsonl',dict(i=i,q=facts(t)[0],reason=reason))
    assert len(accept)>=24,why
    random.Random(121707).shuffle(accept)
    seen=set();first=[];extra=[]
    for t in accept:
        key=facts(t)[0];(extra if key in seen else first).append(t);seen.add(key)
    ranked=first+extra
    if o.name=='bank02':
        assert [t['i'] for t in ranked[:24]]==[t['i'] for t in rows(b/'bank01/train.jsonl')]
        assert [t['i'] for t in ranked[24:28]]==[314,228,336,399]
        write(o/'exclusion.json',dict(ids=[367,181,359,107],append=[314,228,336,399],note=digest(b/'训练前复查.md')))
        ranked=[t for t in ranked if t['i'] not in {367,181,359,107}]
    selected=ranked[:24]
    assert len({facts(t)[0] for t in selected})==24
    for t in selected:add(o/'train.jsonl',t)
    assert len(set(t['id'].split('||')[0] for t in selected+ds))==164
    shutil.copyfile(PRE/'panel01/dev.jsonl',o/'dev.jsonl')
    from ..tutor_lineage.evaluate import diagnosis
    diagnosis(o,ds)
    gold={v['id']:v for v in rows(PRE/'baseline01/diagnosis.jsonl')}
    assert read(o/'diagnosis.json')==read(PRE/'baseline01/diagnosis.json')
    assert all(gold[t['id']]['input']==t['prediction'] and split(t)[2].startswith(t['prediction']) for t in ds)
    write(o/'receipt.json',dict(passed=True,source=rev,why=dict(why),n=len(selected),distinct=min(len(first),24),seed=121707,
          files={f.name:digest(f) for f in o.iterdir()},plan=digest(b/'循环方案.md')))
    print(why,len(first),[t['i'] for t in selected],sum(len(t['step']) for t in selected))
def choose(f,b,e):
    if any('?' in s for s in [f,b,e]) or not f:return 'all'
    if not b or not e:return 'history'
    if set(e)&set('MUD'):return 'hint'
    return 'all'
def decisions(o,report,key):
    o.mkdir();b=o.parent
    src=b/report
    assert read(src/'receipt.json')['sha']==digest(src/'items.jsonl')
    table={(x['i'],x['name']):x for x in rows(src/'items.jsonl')}
    ts=rows(b/'bank02/train.jsonl');counts=Counter()
    for t in ts:
        vs=[table[t['i'],key+'_'+c] for c in 'FBE']
        codes=['' if x['ok'] else x['code'] for x in vs]
        mode=choose(*codes)
        counts[mode]+=1
        add(o/'decisions.jsonl',dict(i=t['i'],q=facts(t)[0],codes=codes,j=[x['j'] for x in vs],mode=mode))
    assert len(table)==3*len(ts)
    write(o/'receipt.json',dict(sha=digest(o/'decisions.jsonl'),key=key,report=report,n=24,counts=dict(counts)))
    print(counts)
def mass(t,mode):
    return {'all':t['boundary']/len(t['step']),'history':0.8,'hint':0.2}[mode]
def batch_plan(ts,dec,r,arm):
    order=list(ts);random.Random(121710+r).shuffle(order)
    jobs=[]
    for j,t in enumerate(order):
        p=order[j-1] if arm=='perm' else t
        kind='all' if arm=='once' else dec[p['i']]
        jobs.append(dict(i=t['i'],from_i=p['i'],mode=kind,mass=mass(t,kind)))
    return [jobs[j:j+2] for j in range(0,len(order),2)]
def build(o,kind,r='0',prior='-',decision='-',first='-',smoke='-'):
    r=int(r);b=o.parent;src=b/'bank02';o.mkdir()
    assert read(src/'exclusion.json')['note']==digest(b/'训练前复查.md')
    z=read(src/'receipt.json');assert z['passed'] and z['plan']==digest(b/'循环方案.md')
    for f in ('train.jsonl','dev.jsonl'):
        assert digest(src/f)==z['files'][f]
        shutil.copyfile(src/f,o/f)
    ts=rows(o/'train.jsonl');assert len(ts)==24
    arms={};stage=o.name.removesuffix('_in')
    if kind=='read':
        assert r==0
        shutil.copyfile(b/'fit02_in/replay.jsonl',o/'replay.jsonl')
    else:
        assert r in [1,2,3] and kind in ['short','train']
        if kind=='train':
            assert read(b/('recheck_'+smoke)/'ok.json')['passed']
            sm=read(b/(smoke+'_in')/'manifest.json')
            assert sm['kind']=='short' and sm['code']['worker.py']==digest(HERE/'cycle.py')
        if r>1:
            assert read(b/('audit_'+prior)/'ok.json')['passed']
            assert read(b/(prior+'_in')/'manifest.json')['round']==r-1
        for name in (['live'] if kind=='short' else ['live','once','perm']+(['fixed'] if r>1 else [])):
            d=first if name=='fixed' else decision
            path=b/d;rc=read(path/'receipt.json')
            assert digest(path/'decisions.jsonl')==rc['sha'] and rc['key']==('parent' if name=='fixed' or r==1 else 'live')
            data=rows(path/'decisions.jsonl')
            assert [v['i'] for v in data]==[t['i'] for t in ts]
            prev=None
            if r>1:
                tag='live' if name=='fixed' and r==2 else name
                prev=read(b/prior/'result'/(tag+'_receipt.json'))
                assert prev['stage']==prior and prev['count']==(r-1)*12
            batches=batch_plan(ts,{v['i']:v['mode'] for v in data},r,name)
            arms[name]=dict(prior=prev,batches=batches[:1] if kind=='short' else batches,
                  feedback=name=='live' and r<3 and kind=='train',decisions=d,dec_sha=rc['sha'])
        if r==1 and kind=='train':assert arms['live']['batches'][0]==sm['arms']['live']['batches'][0]
    m=dict(kind=kind,stage=stage,round=r,seed=1216,parent=digest(PRE/'weights01/live3/adapter_model.safetensors'),
           plan=z['plan'],code={'worker.py':digest(HERE/'cycle.py')},files={f.name:digest(f) for f in o.iterdir()},
           arms=arms,lr=0 if not r else 1e-5,dev_n=140 if r==3 else 16,smoke=smoke)
    write(o/'manifest.json',m)
    print(kind,r,stage,list(arms),m['code'])
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
