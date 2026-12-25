"""Preference over two continuation spans at an exact original prefix. No generated judging."""
from .common import *
from .panels import encoder,encode,save_task
from .cohort import PRE
from . import structure
from .state_release import package
from .paired import boot_rows
import numpy as np
CONTRACT=NEW/'原部署数学片段补充.md'
CONDITIONS=('plain','neutral','structure')
def design():
    return dict(**structure.config(),parts=sha(__file__),protocol2=sha(CONTRACT),
           anchors={p:sha(HERE/('parts_'+p+'.tsv')) for p in ('train','dev')})
def sample(split,gate):
    people=structure.group(split,gate)
    if split=='train':
        stage='struct_audit_train01'
        m=load(pin(stage,root=NEW));assert m['design']==structure.config() and m['split']=='train' and m['checked']
        jobs={x['key']:x for x in rows(pin('struct_train01','tasks.jsonl',NEW))}
        gpu=NEW/m['gpu']
        assert sha(gpu/'result/answers.jsonl')==load(pin(m['gpu'],root=NEW))['hashes']['result/answers.jsonl']
        answers={x['key']:x for x in rows(gpu/'result/answers.jsonl')}
        ref={x['u']:x for x in rows(pin(stage,'samples.jsonl',NEW)) if x['condition']=='plain_H'}
    else:
        assert split=='dev'
        accepted=load(pin('decision_accept01'));assert accepted['passed'] and accepted['carried']==140
        docs=rows(C/'dev.jsonl');orig=model_data();person={t['u']:t for t in frozen()}
        labels={z['u']:z for z in rows(pin('decision_history01','samples.jsonl'))}
        assert len(docs)==len(orig)==len(labels)==140
    for t in people:
        u=t['u']
        if split=='train':
            slot=ref[u];k=slot['key'];job=jobs[k];response=answers[k]
            assert slot['q']==t['q'] and t['split']=='train' and u<=420
            assert job['ids']==response['ids']
            raw=slot['math'];tokens=response['tokens'];chat=job['messages']
            ok=u!=71
        else:
            slot=labels[u]['original'];j=slot['index'];d=docs[j];answer=orig[j];subject=person[u]
            assert 561<=u<=700 and labels[u]['q']==subject['q']==t['q']
            assert t['sample_id']==answer['id']==d['id']==subject['id'] and t['t']==subject['t']
            assert d['prediction']==subject['prediction']==answer['prediction']
            assert answer['prompt']==public_ids(encoder(),d['public'])
            assert slot['text']==answer['content'] and slot['arm']=='original'
            assert slot['label']['math'] in ('E','M')
            raw=answer['content'];chat=d['public'];tokens=answer['tokens']
            ok=slot['label']['math']=='M'
        assert raw==encoder().decode(tokens,skip_special_tokens=True)
        assert [c['role'] for c in chat]==['system','user']
        t.update(chat=chat,raw=raw,tokens=tokens,orig_good=ok)
    assert sum(x['orig_good'] for x in people)==(5 if split=='train' else 9)
    return people
def span(t,original,edit):
    whole=t['raw'];seq=t['tokens']
    dec=lambda a:encoder().decode(a,skip_special_tokens=True)
    assert whole.count(original)==1 and original!=edit
    i=whole.index(original)
    l=max(j for j in range(len(seq)) if len(dec(seq[:j]))<=i and whole.startswith(dec(seq[:j])))
    r=min(j for j in range(l+1,len(seq)+1) if len(dec(seq[:j]))>=i+len(original) and whole.startswith(dec(seq[:j])))
    prev=seq[:l];part=seq[l:r];a=dec(part);b=a.replace(original,edit)
    assert a!=b and encode(a)==part and len(encode(b))==len(part),(t['u'],repr(a),repr(b),len(part),len(encode(b)))
    assert not {151645,151643}&set(prev+part) and dec(prev)+a==dec(seq[:r])
    assert dec(prev+encode(b))==dec(prev)+b and len(prev)>0
    return prev,a,b
def conditions(t):
    _,store=package()
    m=store.get_item(t['q'])['math'];structure.inspect_math(t['q'],m)
    full=structure.memo(m)[1]
    baseline=t['chat']
    def attach(note):
        new=[dict(role='system',content=baseline[0]['content']+'\n备课用，请勿直接照抄。'+note),baseline[1]]
        assert new[1]==baseline[1]
        return new
    def n(chat):return len(public_ids(encoder(),chat))
    ref=attach(full);L=n(ref)
    for i in [0,1,-1,2,-2]:
        neutral=attach(structure.pad('',L-n(attach(''))+i))
        if n(neutral)==L:break
    assert n(neutral)==L>n(baseline)
    return dict(plain=baseline,neutral=neutral,structure=ref)
def construct(mode,g,*args):
    assert mode=='math' and not args
    p=HERE/('parts_'+g[0]['split']+'.tsv')
    lines=[line.split('\t') for line in read(p).splitlines()]
    edits={int(u):(a,b,n) for u,a,b,n in lines}
    assert set(edits)=={t['u'] for t in g} and len(lines)==len(edits)==len(g)
    tasks={};roster=[]
    for t in g:
        u=t['u'];a,b,note=edits[u]
        prev,old,new=span(t,a,b);place=int(hashlib.sha256(('1218/'+str(u)).encode()).hexdigest()[:4],16)%2
        texts=[old,new] if not place else [new,old]
        gold=place if t['orig_good'] else 1-place
        chat=conditions(t);alternatives=[encode(z)+[151645] for z in texts]
        for c in CONDITIONS:
            messages=chat[c];ids=public_ids(encoder(),messages)+prev
            assert len(ids)<2048
            if c=='plain':assert ids==public_ids(encoder(),t['chat'])+t['tokens'][:len(prev)]
            v=dict(messages=messages,plan_tokens=prev,tail='',ids=ids,texts=texts,alternatives=alternatives)
            tok=save_task(tasks,v)
            roster.append(dict(key=tok,u=u,q=t['q'],orig_good=t['orig_good'],cluster=package()[1].get_item(t['q'])['cluster'],
                 condition=c,anchor=a,other=b,why=note,original=place,gold=gold,generated_prefix=len(prev),
                 len_prompt=len(ids),nt=len(alternatives[0])-1))
    assert len(tasks)==len(roster)==len(g)*3
    return roster,tasks
def panel(out,split,gate):
    s=sample(split,gate);roster,tasks=construct('math',s)
    dump(out/'samples.jsonl',roster);dump(out/'tasks.jsonl',tasks.values())
    write(out/'verified.json',dict(mode='math',extension='parts',gate=gate,params=[],split=split,design=design(),
         plan=sha(PRE),worker=sha(HERE/'worker.py'),n=len(roster),people=len(s),unique=len(tasks),tasks=sha(out/'tasks.jsonl'),
         api=0,updates=0))
    print(split,len(s),'good',sum(t['orig_good'] for t in s),'tasks',len(tasks),'span',min(x['nt'] for x in roster),max(x['nt'] for x in roster))
def transitions(g,a,b,field='margin'):
    data=np.array([[t[c][field] for c in (a,b)] for t in g])
    w=boot_rows(g);delta=data[:,1]-data[:,0]
    bits=(data>0).astype(int)
    shift=bits[:,1]-bits[:,0]
    labels=lambda v:'positive' if v>0 else 'negative' if v<0 else 'tie'
    changes=Counter(labels(x)+'_to_'+labels(y) for x,y in data)
    return dict(n=len(g),clusters=len({t['cluster'] for t in g}),before=int(bits[:,0].sum()),after=int(bits[:,1].sum()),
          repair=changes['negative_to_positive'],harm=changes['positive_to_negative'],
          transition=changes,ties=(data==0).sum(axis=0).tolist(),
          net=float(shift.mean()),ci95=np.quantile(w@shift,[.025,.975]).tolist(),mean_delta=float(delta.mean()),
          ci95_delta=np.quantile(w@delta,[.025,.975]).tolist(),margin_improved=int((delta>0).sum()))
def audit(out,gpu):
    from .receipt import receive
    info,g,roster,tasks,answers=receive(gpu)
    assert info['extension']=='parts' and info['design']==design() and info['mode']=='math'
    checks=[];by={};cases={}
    for x in roster:
        k=x['key'];j=x['gold'];u=x['u'];task=tasks[k];y=answers[k]
        assert task['alternatives']==y['tokens'] and task['ids']==y['ids']
        n=x['nt'];l=x['len_prompt']
        assert y['start_logit']==l-1 and y['last_logit']==l+n-1 and all(a[-1]==151645 for a in y['tokens'])
        r=np.array(y['logp'])
        assert r.shape==(2,n+1) and np.isfinite(r).all() and (r<=0).all()
        dif=[i for i,(p,q) in enumerate(zip(*y['tokens'],strict=True)) if p!=q];f=dif[0]
        assert f==y['first'] and f<n and np.allclose(r[0,:f],r[1,:f],rtol=1.e-5,atol=1.e-4)
        assert abs((r[0,f]-r[1,f])-np.subtract(*y['first_logits']))<1.e-4
        assert by.setdefault(u,(task['plan_tokens'],y['tokens'],j))==(task['plan_tokens'],y['tokens'],j)
        d=r[j]-r[1-j]
        v=dict(margin=float(d[:n].sum()),immediate=float(d[f]),with_eos=float(d.sum()),lp=r[:,:n].sum(1).tolist(),
          len_prompt=l,correct=bool(sum(d[:n])>0),key=k)
        checks.append(dict(**x,**{k:v[k] for k in ['margin','immediate','with_eos','lp','correct']},differences=dif))
        row=cases.setdefault(u,{k:x[k] for k in ['u','q','cluster','orig_good','anchor','other','why','nt','generated_prefix']})
        row[x['condition']]=v
    data=list(cases.values())
    assert len(data)==len(g) and all(t['structure']['len_prompt']==t['neutral']['len_prompt'] for t in data)
    dump(out/'samples.jsonl',data);dump(out/'evidence.jsonl',checks)
    stats={}
    for z,ok in [('all',None),('original_good',True),('original_wrong',False)]:
        sub=[t for t in data if ok==None or t['orig_good']==ok]
        stats[z]=dict(n=len(sub),correct={c:sum(t[c]['correct'] for t in sub) for c in CONDITIONS},
          pairs={a+'_to_'+b:{field:transitions(sub,a,b,field) for field in ['margin','immediate','with_eos']}
             for a,b in [('plain','structure'),('neutral','structure'),('plain','neutral')]})
    write(out/'groups.json',stats)
    write(out/'verified.json',dict(**info,checked=True,gpu=gpu,receipt=sha(pin(gpu,root=NEW)),
       original_tokens=True,same_student_prefix=True,equal_span=True,end_excluded=True,boot=50000,seed=1218))
    for z,v in stats.items():print(z,v['correct'],v['pairs']['neutral_to_structure']['margin'])
def run(out,mode,*args):{'panel':panel,'audit':audit}[mode](out,*args)
