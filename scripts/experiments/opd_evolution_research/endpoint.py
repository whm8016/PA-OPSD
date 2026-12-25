"""Join immutable public panels to the official release. Targets seen after inputs are sealed."""
from collections import Counter
from .common import *
from .score import paired
CHOICES=BASE/'error_followup_20261218_r1/choices03'
OFF=BASE/'diagnosis_privilege_20261208_r3/data'
UPSTREAM='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
LABEL=['Conceptual Gap','Procedural Error','Recall Failure','Transfer Deficit']
def measure(gold,guess):
    assert len(gold)==len(guess)>0 and set(gold)<=set(LABEL)
    names=LABEL+['unparsed']
    mat=[[0]*5 for _ in LABEL]
    for a,b in zip(gold,guess,strict=True):
        mat[LABEL.index(a)][names.index(b) if b in LABEL else 4]+=1
    classes={}
    for j,name in enumerate(LABEL):
        tp=mat[j][j];n=sum(mat[j]);nc=sum(r[j] for r in mat)
        classes[name]=dict(n=n,hit=tp,assigned=nc,recall=tp/max(1,n),f1=2*tp/max(1,n+nc))
    return dict(n=len(gold),correct=sum(c['hit'] for c in classes.values()),macro=sum(c['f1'] for c in classes.values())/4,
                classes=classes,labels=names,matrix=mat,empty=sum(r[4] for r in mat))
def split(x):
    head,tail=x['public'][1]['content'].split('\n学情记录\n')
    card,out=tail.split('\n预测诊断：')
    assert out.startswith(x['prediction']+'\n教学策略：')
    return head,json.loads(card),out
def joined(original,harness):
    # Replace only the old fact list. Diagnosis and teaching strategy remain paired.
    a=original['public'];b=harness['public']
    assert b[0]==a[0]
    return [b[0],dict(b[1],content=b[1]['content'].split('\n预测诊断：')[0]+'\n预测诊断：'+a[1]['content'].split('\n预测诊断：')[1])]
def run(out):
    assert read(OFF/'manifest.json')['upstream']==UPSTREAM
    refs=[OFF/'official/upstream'/n for n in ('eval_ai_tutor.py','compute_ai_tutor_eval_metrics.py')]
    assert list(map(sha,refs))==['53fbda4a99660500216e8ee80be76a815da345182c25e7dae394d85b089d4212','44e2106d228f6597a1ab99ff8b4b0fd715026815701d5f1a90341024de808a0a']
    public=PANEL/'dev.jsonl';release=BASE/'harness_release_20261216_r2/public.jsonl'
    assert sha(public)=='49f71a9be049c7c2ca789c0c3ddc17c47199ab50cdf0a9bcfebd760c7c42b76d'
    assert sha(release)=='888e8392ce36e2d1cf49cfa15838ab78c564a892c680a59079465e04516f4821'
    source=BASE/'step_state_20261218_r1'
    people=seal(source/'replica01/samples.jsonl');p=rows(people)[140:]
    cur=OFF/'official/inputs.jsonl'
    files=[CHOICES/('dev'+name+'.jsonl') for name in ['','_ask','_hint','_policy']]
    for f in files:assert sha(f)==read(CHOICES/'config.json')['files'][f.name]
    orig,ask,hint,state=map(rows,files)
    assert orig==rows(public)
    har=rows(release)[140:]
    deployed=[]
    for i,(x,b,h,r,s,u,w) in enumerate(zip(p,orig,har,rows(cur),state,ask,hint,strict=True)):
        key=x['id'];q=x['current']
        assert h['baseline']==b['prediction']==s['prediction']==u['prediction']==w['prediction']
        assert key==h['id']==b['id']==s['id']==u['id']==w['id']==r['_key'] and q==s['q']
        assert len(r['history_info'])==199 and x['u']==s['u']==561+i
        ch,oc,ot=split(b);hh,hc,ht=split(h)
        assert ch==hh=='当前题\n'+r['question_info'] and ch.startswith('当前题\n['+q+']\n')
        assert x['time']==s['t']==ch.rsplit('时间: ',1)[1].splitlines()[0]
        lst=[]
        for card in [oc,hc]:
            hz=card.pop('可引用历史');pos=[]
            for old in hz:
                qq=old.splitlines()[0][1:-1];stamp=old.rsplit('时间: ',1)[1].splitlines()[0]
                assert stamp<x['time'] and old in r['history_info']
                j=[k+1 for k,value in enumerate(r['history_info']) if value==old]
                pos.append(dict(q=qq,time=stamp,correct=int(old.endswith('结果: 正确')),positions=j))
            lst.append(pos)
        assert hc==oc
        assert all(j in z['positions'] for j,z in zip(h['positions'],lst[1],strict=True))
        assert [(row['q'],row['t'],row['y']) for row in s['card']]==[(a['q'],a['time'],a['correct']) for a in lst[0]]
        middle=joined(b,h)
        if h['prediction']==b['prediction']:assert middle==h['public']
        for a in [u,w]:
            assert a['public'][0]['content'].startswith(b['public'][0]['content']) and a['public'][1]['content'].startswith(b['public'][1]['content'].rsplit('\n',1)[0]+'\n')
        assert s['choice'].keys()=={'total','own','other'} and set(s['choice'].values())<={'ask','hint'}
        assert all(v['t']<s['t'] for v in s['current']['batches'])
        deployed.append(dict(idx=i,u=x['u'],id=key,q=q,time=x['time'],prediction=h['prediction'],baseline=b['prediction'],
               original=b['public'],facts=middle,harness=h['public'],cards=lst,choice=s['choice'],
               control={n:dict(system=z['public'][0],tail=z['public'][1]['content'].split('教学策略：')[-1].split('\n',1)[1]) for n,z in zip(('ask','hint'),(u,w))}))
    assert len(set(v['id'] for v in deployed))==len(deployed)==140
    lines(out/'public.jsonl',deployed)
    sign=sha(out/'public.jsonl')
    labels=seal(source/'diagnosis01/samples.jsonl')
    assert sha(labels)=='7da1d361d349e034530a5b28dc9acfaaeb8ea671ff0e0d86b73b9f66ab93f7c7'
    gold=rows(labels)[560:]
    sample=[]
    for a,z in zip(deployed,gold,strict=True):
        assert a['id']==z['id'] and a['q']==z['q'] and a['u']==z['index']+1
        sample.append(dict(id=a['id'],u=a['u'],q=a['q'],cluster=a['q'],gold=z['gold'],original=a['baseline'],harness=a['prediction'],
                    increment=int(a['prediction']==z['gold'])-int(a['baseline']==z['gold'])))
    assert sha(out/'public.jsonl')==sign
    scores={m:measure([z['gold'] for z in sample],[z[m] for z in sample]) for m in ('original','harness')}
    lines(out/'samples.jsonl',sample)
    stats=dict(n=len(sample),questions=len(set(z['q'] for z in sample)),changed=sum(z['original']!=z['harness'] for z in sample),
        cards=[sum(len(a['cards'][i]) for a in deployed) for i in (0,1)],same_card=sum(a['original']==a['facts'] for a in deployed),
        states={k:Counter(a['choice'][k] for a in deployed) for k in ('total','own','other')},
        changed_state={k:sum(a['choice']['own']!=a['choice'][k] for a in deployed) for k in ('total','other')},
        sources={str(f):sha(f) for f in [public,release,cur,people,labels,*refs,*files]},upstream=UPSTREAM,
        effect=paired(sample,['increment']),scores=scores,stage='诊断单项离线复核',sealed_input=sign,api=0,steps=0)
    write(out/'report.json',stats)
    print({k:v for k,v in stats.items() if k not in ['sources','scores']})
    print({k:(v['correct'],v['macro']) for k,v in scores.items()})
