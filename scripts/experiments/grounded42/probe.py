"""No-update seven-way replay on fixed train-only prefixes. Never sees development replies."""
from pathlib import Path
from collections import Counter
import sys, re, math, shutil, time
import numpy as np
from . import R,SRC,J,PRIOR,PRE,EOS,DEVICES,TEACHER,hidden,read,rows,dump,lines,sha,fixture,header,qid,card
from .adapt import E,CONDITIONS
from .targets import freeze
from ..dk_teacher128.remote import connect,parent
from ..tutor_harness20.design import tokenizer,ids,encode

def span(tokens,s,left,right):
    assert 0<=left<right<=len(s)
    tok=tokenizer()
    assert tok.decode(tokens,skip_special_tokens=False)==s
    # Containing tokens, never re-tokenize a generated continuation.
    a,b=0,len(tokens)
    for k in range(1,len(tokens)+1):
        pre=tok.decode(tokens[:k],skip_special_tokens=False)
        if len(pre)<=left and s.startswith(pre):a=k
        if len(pre)>=right and pre.startswith(s[:right]):
            b=k
            break
    assert 0<=a<b<=len(tokens)
    first=tok.decode(tokens[:a],skip_special_tokens=False)
    tail=tok.decode(tokens[:b],skip_special_tokens=False)
    assert s.startswith(first) and tail.startswith(s[:right])
    return dict(char=[left,right],start=a,end=b,fragment=s[left:right],coverage=tail[len(first):],
        token_ids=tokens[a:b],n=b-a)

def question(tokens,s):
    qs=[m for m in re.finditer(r'[^。！？?!\n]+[?？]',s)]
    if qs:
        l,r=qs[-1].span()
    else:
        l,r=s.rfind('。',0,len(s)-1)+1,len(s)
        assert any(word in s[l:r] for word in ('请先','先求'))
    return span(tokens,s,l,r)

def samples():
    c=R/'clean_fit01'
    assert read(c/'verified.json')['n']==140 and not read(c/'verified.json')['smoke']
    p=c/'result/rollouts.jsonl'
    assert read(c/'returned.json')['files']['result/rollouts.jsonl']==sha(p)
    f=E/'conditions.jsonl'
    assert sha(f)==read(E/'setup.json')['choices'] and sha(R/'教师干预约定.md')==read(E/'setup.json')['plan']
    return rows(f),rows(p),fixture('clean')

def view(a,b):
    from .readout import normalize
    ms,rs,fit=samples()
    for x,y,z in list(zip(ms,rs,fit,strict=True))[a-1:b]:
        hs=[]
        for h in card(z)['可引用历史']:
            t=normalize(h.split('知识点:')[0].split(']\n',1)[1].split('\nA:')[0])[3:45]
            hs.append(h.splitlines()[0]+('✓' if h.endswith('正确') else '×')+t)
        print(x['i'],x['q'],' '.join(hs))
        print(y['response'].replace('\n',' ').removesuffix('<|im_end|>'))

def mark():
    observed={}
    for p in sorted(E.glob('audit*.tsv')):
        for l in p.read_text('utf8').splitlines():
            i,category,quote,note=l.split('\t');i=int(i)
            assert i not in observed and category in ('掌握','题干','正误','过程','未知','无') and note
            assert (quote=='-')==(category in ('未知','无'))
            observed[i]=(category,quote,note)
    return observed

def prepare(lock=True):
    m=mark()
    ms,rs,fit=samples()
    flagged=[];payload=[]
    for x,y,z in zip(ms,rs,fit,strict=True):
        i=x['i']
        assert x['id']==y['id']==z['id'] and y['teacher']==encode(x['prompts']['clean'])
        assert list(x['prompts'])==list(CONDITIONS) and y['gold']==ids(z['content'])+[EOS]
        assert y['prompt']==encode(z['public'])
        if i not in m:continue
        risk,quote,note=m[i]
        text=y['response']
        assert tokenizer().decode(y['tokens'],skip_special_tokens=False)==text
        bad=None
        if quote!='-':
            assert quote in text,(i,quote,text[:115])
            j=text.index(quote)
            bad=span(y['tokens'],text,j,j+len(quote))
        good=question(y['gold'][:-1],z['content'])
        pos={'target':good['start'],'sample':bad['start'] if bad else 0}
        flagged.append(dict(i=i,id=x['id'],q=x['q'],risk=risk,note=note,bad=bad,good=good))
        # Provide no feedback labels, reward, student IDs of other examples, or human solutions as input.
        payload.append(dict(i=i,id=x['id'],prompts=x['prompts'],sample=y['tokens'],target=y['gold'][:-1],focus=pos))
    print('marked',len(flagged),Counter(x['risk'] for x in flagged))
    if not lock:return
    assert len(m)==len(payload)==128
    for name,ys in [('boundaries',flagged),('probe',payload)]:
        path=E/(name+'.jsonl')
        if not path.exists():lines(path,ys)
        assert rows(path)==ys
    meta=dict(protocol=sha(R/'教师干预约定.md'),setup=sha(E/'setup.json'),source=sha(R/'clean_fit01/result/rollouts.jsonl'),
              n=128,probe=sha(E/'probe.jsonl'),boundaries=sha(E/'boundaries.jsonl'),marks={f.name:sha(f) for f in sorted(E.glob('audit*.tsv'))},
              trainer=sha(SRC/'probe_gpu.py'),checked=sum(bool(z['bad']) for z in flagged),questions=sum('？' in z['good']['fragment'] for z in flagged))
    if not (E/'locked.json').exists():dump(E/'locked.json',meta)
    assert read(E/'locked.json')==meta
    return payload

def selection(j):
    if j.name.startswith('focus_'):
        from .focus import F,ORDER
        return F,ORDER
    assert j.name.startswith('probe_')
    return E,CONDITIONS

def package(j,short):
    case,names=selection(j)
    if case==E:
        data=prepare(True)
    else:
        from .focus import prepare as supplemental
        data=supplemental()
    p=j/'payload'
    p.mkdir(parents=True)
    assert sha(PRIOR/'gpu.py')=='8040fd7d6573e2bfbc5541ff4d908c6643f326d867db5430c7ceb8efa1d514ab'
    boot=(PRIOR/'gpu.py').read_text('utf8').split('@torch.inference_mode()')[0]
    assert 'warm.audit(net, parent, initial=True)' in boot and 'start = time.time()' in boot
    (p/'boot.py').write_bytes(boot.encode())
    assert sha(PRE/'code.zip')==read(R/'plan.json')['components']['code.zip']
    for f in [PRE/'code.zip',SRC/'probe_gpu.py']:shutil.copyfile(f,p/f.name)
    for f in p.glob('*.py'):compile(f.read_text('utf8'),str(f),'exec')
    lines(p/'probe.jsonl',data[:4] if short else data)
    cfg=dict(seed=42,parent=TEACHER,uuid=DEVICES[21592],smoke=short,conditions=list(names),lock=sha(case/'locked.json'),
             sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/'bind.json',cfg)
    return cfg

def verify(j):
    case,names=selection(j)
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    p=j/'payload';d=j/'result'
    cfg=read(p/'bind.json')
    short=cfg['smoke'];n=4 if short else 128
    assert cfg['parent']==TEACHER and cfg['uuid']==DEVICES[21592] and cfg['lock']==sha(case/'locked.json')
    assert cfg['conditions']==list(names)
    assert all(sha(p/f)==h for f,h in cfg['sha'].items())
    assert cfg['sha']['probe_gpu.py']==sha(SRC/'probe_gpu.py')==read(case/'locked.json')['trainer']
    ret=read(j/'returned.json')
    assert ret['exit']==0 and sha(j/'return.tar')==ret['archive'] and all(sha(j/f)==h for f,h in ret['files'].items())
    data=rows(p/'probe.jsonl')
    assert data==rows(case/'probe.jsonl')[:n] and sha(case/'probe.jsonl')==read(case/'locked.json')['probe']
    done=read(d/'done.json')
    assert done['steps']==done['gradients']==0 and done['teacher']==TEACHER and done['n']==n and done['deterministic']
    check=rows(d/'measurements.jsonl')
    count=0;maxerr=0;shape=0;keys=set()
    assert len(check)==len(data)==n
    with safe_open(d/'anchor.safetensors',framework='pt',device='cpu') as file:
        for x,y in zip(data,check,strict=True):
            assert (x['id'],x['i'])==(y['id'],y['i']) and list(y['conditions'])==list(names)
            for k,u in y['conditions'].items():
                t=encode(x['prompts'][k])
                assert t==u['prompt']
                for side in ('sample','target'):
                    ans=x[side];v=u[side];lp=np.array(v['lp'])
                    assert len(ans)==len(lp) and np.all(np.isfinite(lp)) and lp.max()<1e-5
                    assert v['first']==len(t)-1 and v['last']==len(t)+len(ans)-2
                    count+=len(lp)
                    maxerr=max(maxerr,float(np.max(abs(lp-np.array(v['token_logit'])+np.array(v['log_z'])))))
                    if x['i']<=4:
                        zkey=f"{x['i']}_{k}_{side}"
                        keys.add(zkey)
                        g=file.get_tensor(zkey).double()
                        pos=x['focus'][side]
                        assert v['focus']==pos and v['index']==len(t)+pos-1 and torch.isfinite(g).all() and len(g)==152064
                        maxerr=max(maxerr,abs(lp[pos]-g.log_softmax(0)[ans[pos]].item()))
                        shape=max(shape,v['shape_delta'])
        assert set(file.keys())==keys
    assert count==done['n_positions'] and maxerr<1e-4
    if not short:
        sm=R/j.name.replace('_fit','_smoke')
        assert rows(sm/'result/measurements.jsonl')==check[:4]
    info=dict(fit=0,forward=n,dev=0,api=0,updates=0,gradients=0,parent=TEACHER,sha=sha(d/'measurements.jsonl'),
        positions=count,checks=len(keys),maxerr=float(maxerr),shape_delta=shape,elapsed=done['elapsed'],
        anchor=sha(d/'anchor.safetensors'),short=short,locked=sha(case/'locked.json'),first_replayed=not short)
    if not (j/'verified.json').exists():dump(j/'verified.json',info)
    assert read(j/'verified.json')==info
    print(info)

def run(name):
    assert re.fullmatch('(?:probe|focus)_(smoke|fit)[0-9]{2}',name)
    short='_smoke'in name
    j=R/name
    cfg=package(j,short) if not j.exists() else read(j/'payload/bind.json')
    case,names=selection(j)
    assert cfg['smoke']==short and cfg['lock']==sha(case/'locked.json') and cfg['conditions']==list(names)
    assert cfg['sha']['probe_gpu.py']==sha(SRC/'probe_gpu.py')
    if not short:
        pilot=R/name.replace('_fit','_smoke')
        assert read(pilot/'verified.json')['forward']==4
        pilot_cfg=read(pilot/'payload/bind.json')
        assert cfg['lock']==pilot_cfg['lock'] and all(pilot_cfg['sha'][k]==cfg['sha'][k] for k in ('probe_gpu.py','code.zip','boot.py'))
    ctl=connect(R,21592,DEVICES[21592])
    s=ctl.ship
    cmd=f'flock -n -E 96 "$HOME/opsd-bupt/experiment-{DEVICES[21592]}.lock" {s.PY} -B -u probe_gpu.py {s.MODEL} {parent}'
    if not (j/'launched.json').exists():
        while ctl.queue():
            print('queue busy',time.time())
            time.sleep(24)
        s.launch(j,j/'payload',cmd,5400)
    rec=read(j/'launched.json')
    assert rec['remote']==s.WHERE+'/'+name and rec['command']==cmd and rec['sha']==sha(j/'send.tgz')
    if not (j/'returned.json').exists():s.collect(j,rec['remote'],5400)
    verify(j)
if __name__=='__main__':
    act,*args=sys.argv[1:]
    if act=='show':view(*map(int,args))
    elif act=='check':prepare(False)
    elif act=='prepare':prepare()
    elif act=='verify':
        for v in args:verify(R/v)
    elif act=='run':
        hidden()
        for v in args:run(v)
    else:raise ValueError(act)
