"""Post-run audit. Keep the trained R2 package immutable. Build offline candidates only."""
import copy, re, sys, hashlib
from collections import Counter
from . import R,rows,read,sha,lines,dump,prompt,encode,EOS,card,engine,qid
from .plan import verify,DATA,AUD,SPECS
from .referents import gradients
from .prep import inspect_pair

SECOND=R.parent/'reliable128_20261221_r1'
# Left context in the three direct demonstration targets. Do not edit numeric reasoning.
PATCH={
 37:('你做对过那道选高的题。','以前那道题让你选出画对的高。'),
 43:('你做对的那道题问哪条高画得对。','以前那道题问哪条高画得对。'),
 74:('你答对过根据行列提示找黑色方块的题。','之前有道题要根据行列提示找黑色方块。'),
}
def weak(s):
    """Flag identical choices or a single reveal-answer control. Do not decide if a pupil understood."""
    if '单选:' not in s:return ''
    ch=[re.sub(r'\s+','',a) for a in re.findall(r'(?:^|; )\s*[A-Z]:\s*([^;\n]+)',s,re.M)]
    assert ch,s
    if len(ch)==1 and '查看答案' in ch[0]:return '仅有查看答案选项'
    if len(ch)!=len(set(ch)):return '不同选项对应同一内容'
    assert len(ch)>1
    return ''

def candidates(person):
    return {r.splitlines()[0].strip('[]'):weak(r) for r in card(person)['可引用历史'] if weak(r)}

def teacher_line(last,allowed):
    before,lastpiece=last.split('可用于回顾成功经验的题号仅有')
    old,rest=lastpiece.split('。',1)
    ensure=set(re.findall(r'\[(\d+)\]',old))
    assert ensure>allowed
    select='、'.join(k for k in old.split('、') if k.strip('[]') in allowed)
    if allowed:
        repl='可用于回顾成功经验的题号仅有'+select+'。'+rest
    else:
        repl='只比较题目的数学关系，不评价以前的表现。保留清楚的数学解释和分步提示，最后让学生自己完成下一步，不直接给出答案。给孩子说题意，不显示编号。'
    safe=before+'只有一个查看答案选项或多个选项内容重复的旧题，只能比较题意。'+repl
    assert set(re.findall(r'\[(\d+)\]',safe))==allowed
    return safe

def replace(x,m,w,allowed):
    num=m['row']
    assert x['i']+1==num and x['kind']=='X' and not x['extra'] and x['corr'] is None
    y=copy.deepcopy(x);s=m['demo']
    assert x['full']==encode(s)+[EOS] and len(w)==1
    source=y['teacher'][-1]['content']
    pre,last=source.rsplit('\n',1)
    last2=teacher_line(last,allowed)
    y['teacher'][-1]['content']=pre+'\n'+last2
    assert source.startswith(x['public'][-1]['content']) and y['public']==x['public']
    if num in PATCH:
        old,new=PATCH[num];assert s.startswith(old) and s.count(old)==1
        s=new+s[len(old):];y['full']=encode(s)+[EOS]
        assert not re.search('做对|答对|掌握|正确|题号',s)
    else:
        assert num==46 and not m['evidence']
    assert engine().decode(y['full'][:-1])==s and y['full'][-1]==EOS
    assert set(re.findall(r'\[(\d+)\]',y['teacher'][-1]['content'][len(x['public'][-1]['content']):]))==allowed
    assert {k for k in x if x[k]!=y[k]}==({'teacher','full'} if num in PATCH else {'teacher'})
    return y,dict(row=num,old=m['demo'],new=s,before=last,after=last2,old_count=len(x['full']),
        new_count=len(y['full']),prompt_len=len(prompt(y['public'])),teacher_len=len(prompt(y['teacher'])),discard=w)

def load_runs():
    a=R/'full_check01/verified.json';pr=read(a);assert pr['matched']==128
    evidence={};runs={}
    for k,tag in pr['runs'].items():
        if k in ('raw','b0'):continue
        m=R/tag/'verified.json';source=R/tag/'result/rollouts.jsonl';v=read(m)
        assert pr['artifacts'][k]==sha(m) and v['artifacts'][source.name]==sha(source)
        runs[k]={e['i']+1:e for e in rows(source)}
        assert len(runs[k])==128
        evidence[k]=sha(source)
    assert set(runs)==set(SPECS)-{'raw','b0'}
    return runs,evidence

def inspect_alert(m,x,y,w,runs):
    i=m['row'];rec={k:z[i] for k,z in runs.items()};obs={}
    mark=gradients(m['demo'],PATCH[i][0],rec) if i in PATCH else None
    for a,z in rec.items():
        assert z['id']==x['id']==m['id'] and z['kind']=='X'
        assert z['prompt']==prompt(x['public']) and z['gold']==x['full'] and all(z['keep'])
        assert z['input_shift_verified'] and not z['extra']
        if SPECS[a][1]:
            assert z['teacher']==prompt(x['teacher'])!=prompt(y['teacher'])
            obs[a]=dict(reply=z['response'],active=sum(g>0 for g in z['kl_gradient']),total=len(z['tokens']))
        else:assert z['teacher'] is None
    assert set(obs)=={'b2','b4','b5','b6'}
    return dict(direct=mark,online=obs,history=[r for r in card(x)['可引用历史'] if r.splitlines()[0].strip('[]') in w])

def run(tag):
    plan=verify();out=R/tag;out.mkdir()
    assert R.name.endswith('_r2')
    other=SECOND/'final01';mo=other/'manifest.json';ex=SECOND/'option01/visible.jsonl'
    assert sha(ex)==read(ex.parent/'manifest.json')['visible_hash']
    assert all(sha(other/f)==read(mo)['output'][f] for f in ['fit.jsonl','cases.jsonl','delivery.jsonl'])
    oldsel={(t['i'],t['prior']):t['warning'] for t in rows(ex)}
    dev=rows(DATA/'dev.jsonl');fit=rows(DATA/'fit.jsonl')
    base=rows(AUD/'audit.jsonl');materials=rows(AUD/'materials.jsonl')
    second=rows(other/'fit.jsonl');cases=rows(other/'cases.jsonl');delivery=rows(other/'delivery.jsonl')
    runs,evidence=load_runs()
    m=[];flags=[];data=[];seen=[[],[]]
    weakdev=[]
    for i,(x,f,a,b,c,h) in enumerate(zip(fit,materials,base,second,cases,delivery,strict=True),1):
        assert x['id']==a['id']==f['id']==b['id']==plan['fit'][i-1]
        assert x['public']==b['public']==f['public'] and x['prediction']==b['prediction']
        assert i==c['i']==h['i']==f['row']==x['i']+1
        assert x['q']==qid(x)==c['q'] and a['legacy_target']==c['body']['R0']
        assert a['demo_valid']==(c['source']=='DK') and b['content']==h['R']
        assert encode(f['demo'])+[EOS]==x['full'] and x['teacher']==f['teacher']
        assert all(v['id']==x['id'] and v['prompt']==prompt(x['public']) for v in [j[i] for j in runs.values()])
        mode=inspect_pair(x)
        meta=card(x)['可引用历史'];w=candidates(x)
        for s in meta:
            q=s.splitlines()[0].strip('[]');seen[0].append(q);assert oldsel[i,q]==weak(s)
        assert w=={p:v for (k,p),v in oldsel.items() if k==i and v}
        m.append(dict(row=i,q=x['q'],learner=x['id'],owner=c['source'],same_public=True,same_source=True,
           same_demo=f['demo']==b['content'],same_teacher=x['teacher']==b['teacher'],
           same_local_target=(f['first'] or {'first':f['demo']})['first']==b['content'],
           archived=f['demo'],alternative=b['content'],first=x['kind'],previous=[e['q'] for e in f['evidence']],
           suggested=h['old'],whitelist=mode['whitelist'],risk=w,other_weak=h['weak_label']))
        if w:
            success=set(mode['whitelist']);assert set(w)<=success
            fixed,changes=replace(x,f,w,success-set(w))
            measured=inspect_alert(f,x,fixed,w,runs)
            flag=dict(**changes,**measured)
            flags.append(flag);data.append(fixed)
        else:
            data.append(x)
    for i,x in enumerate(dev,1):
        assert x['id']==plan['dev'][i-1]
        records=card(x)['可引用历史'];seen[1].extend(s.splitlines()[0].strip('[]') for s in records)
        w=candidates(x)
        if w:
            weakdev.append(dict(row=i,flags=w,old=[r for r in records if weak(r)],question=qid(x)))
    assert [r['row'] for r in flags]==[37,43,46,74] and [r['row'] for r in weakdev]==[91,109,113]
    assert len(data)==len(m)==128 and len(dev)==140
    assert [i for i,(x,y) in enumerate(zip(data,fit),1) if x['full']!=y['full']]==sorted(PATCH)
    assert all(x['public']==y['public'] and x['corr']==y['corr'] and x['extra']==y['extra'] for x,y in zip(data,fit))
    assert [r['row'] for r in m if r['other_weak']]==[37,74]
    same={k:sum(x[k] for x in m) for k in ('same_public','same_source','same_demo','same_teacher','same_local_target')}
    direct=sum(flag['direct']['groups']['b1']['positions'] for flag in flags if flag['direct'])
    lines(out/'comparison.jsonl',m);lines(out/'alert.jsonl',flags);lines(out/'dev.jsonl',weakdev)
    lines(out/'candidate_only.jsonl',data)
    assert rows(out/'candidate_only.jsonl')==data and fit==rows(DATA/'fit.jsonl')
    result=dict(people=len(m),dev=len(dev),origin=dict(Counter(x['owner'] for x in m)),**same,
        weak_fit=len(flags),weak_dev=len(weakdev),visible=[len(s) for s in seen],distinct=[len(set(s)) for s in seen],
        ce_affected=len(PATCH),affected_opening_positions_per_trained_arm=direct,teacher_affected=len(flags),
        total_new_ce=sum(len(r['full']) for r in data),total_old_ce=sum(len(r['full']) for r in fit),
        used=False,api=0,updates=0,program=sha(__file__),plan=sha(R/'plan.json'),readouts=evidence,
        other=sha(mo),option=sha(ex),files={f.name:sha(f) for f in out.iterdir()})
    dump(out/'verified.json',result)
    print({k:v for k,v in result.items() if type(v) is not dict})
if __name__=='__main__':run(*sys.argv[1:])
