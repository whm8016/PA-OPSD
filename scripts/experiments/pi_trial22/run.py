import sys,json,ctypes,traceback,subprocess,statistics,shutil,re
from pathlib import Path
from ..history_retrieval420 import live_gpu as gpu
from ..history_retrieval420.live_gpu import rows,read,dump,sha
D=gpu.ROOT
B=D.parent
O=B/'pi_trial22_20261222_r1'
SRC=Path(__file__).parent
PORT=21647
A=D/'train02_retain_formal/result/adapter'
PIN='4744f362d2de46bc41dae450d621c3d867ea0acdbcf3e699c25b6bc7d01b1e08'
CFG=sha(A/'adapter_config.json')
REMOTE='$HOME/'+gpu.FOLDER+'/train02_retain_formal/result/adapter'
gpu.device_id=gpu.device(PORT)
gpu.device=lambda port:gpu.device_id if port==PORT else None
gpu.ROOT=O
gpu.FOLDER='opsd-bupt/runs/'+O.name
def save(p,x):
    with p.open('x',encoding='utf8') as f:
        for v in x: print(json.dumps(v,ensure_ascii=False),file=f)
def add(p,s):
    return [p[0],dict(role='user',content=p[1]['content']+'\n'+s)]
def records(p):return json.loads(p[1]['content'].split('学情记录\n')[1].splitlines()[0])['可引用历史']
def prepare(folder):
    fixed=read(B/'pedagogical_planning/structure128_20261220_r1/data01/panel.json')['fit']
    old=B/'reliable128_20261221_r1/final01/fit.jsonl'
    assert sha(old)=='df8272bb178451c1940934d53ec2321d996561a720af521b3ff3903101106c40'
    checked=rows(old)
    assert [r['id'] for r in checked]==fixed and len(set(fixed))==128
    assert sha(A/'adapter_model.safetensors')==PIN
    panel=D/'pack02/retain'
    for f,h in read(panel/'manifest.json')['hashes'].items():assert sha(panel/(f+'.jsonl'))==h
    tr={r['id']:r for r in rows(panel/'sft420.jsonl')}
    dev=rows(panel/'dev.jsonl')
    assert set(fixed)<=set(tr) and len(tr)==420 and len(dev)==140
    for j in (0,1):assert not {i.split('||')[j] for i in fixed}&{r['id'].split('||')[j] for r in dev}
    fit=[];inputs=[];changes=0
    for r in checked:
        t=tr[r['id']];p=t['public']; changes+=t['prediction']!=r['prediction']
        assert r['public'][1]['content'].split('学情记录\n')[0]==p[1]['content'].split('学情记录\n')[0]
        lines=r['teacher'][1]['content'].split('教师备课（不照抄）\n')[1].splitlines()
        math=next(l for l in lines if l.startswith('数学提示：'))
        evidence=[l for l in lines if l.startswith('学情依据：')]
        link=[l for l in lines if l.startswith('两题联系：')]
        assert len(link)==len(evidence)<=1
        def pi(parts):return add(p,'教师备课（不照抄）\n'+'\n'.join(parts)) if parts else p
        cs=dict(public=p,evidence=pi(evidence),math=pi([math]),combined=pi(evidence+link+[math]))
        tests=[]
        if evidence:
            q=re.match(r'学情依据：\[(\d+)\]',evidence[0])[1]
            event,=[h for h in records(p) if h.startswith('['+q+']\n')]
            outcome=event.split('结果: ')[-1]
            assert event in records(r['public']) and outcome in ('正确','错误')
            assert '当次'+outcome in evidence[0] or '不评价当时的表现' in evidence[0]
            time=event.split('时间: ')[-1].splitlines()[0]
            for order in [('正确','错误'),('错误','正确')]:
                question=f'本轮只核查历史事实。题号[{q}]的这次作答结果是什么？只回答A或B。A表示{order[0]}，B表示{order[1]}。'
                for draft in ['none','正确','错误']:
                    for kind in (['first','privileged'] if draft=='none' else ['retry','locate']):
                        prompt=cs['combined'] if kind=='privileged' else p
                        extra='' if draft=='none' else f'待复核草稿写的是“该题作答{draft}”。请独立核对，必要时修正。'
                        if kind=='locate':extra+=f'请定位时间为{time}的对应作答，检查结果字段。'
                        tests.append(dict(mode=kind,correct='AB'[order.index(outcome)],draft=draft,truth=outcome,
                                      messages=add(prompt,extra+question)))
        inputs.append(dict(id=t['id'],contexts=cs,content=r['content'],tests=tests))
        fit.append(dict(id=t['id'],prediction=t['prediction'],public=p,teacher=cs['combined'],content=r['content']))
    assert sum(bool(r['tests']) for r in inputs)==118
    save(folder/'fit.jsonl',fit);save(folder/'data.jsonl',inputs);save(folder/'dev.jsonl',dev)
    dump(folder/'manifest.json',dict(ids=fixed,dev=[v['id'] for v in dev],parent=PIN,cfg=CFG,changes=changes,
        fit=sha(folder/'fit.jsonl'),data=sha(folder/'data.jsonl'),dev_sha=sha(folder/'dev.jsonl'),entry=sha(Path(__file__))))
def probe(root):
    prepare(root)
    items=rows(root/'data.jsonl')
    for n in [4,128]:
        src=root/f'input{n}.jsonl';save(src,items[:n])
        d=gpu.launch(PORT,root.name+f'_p{n}',{'probe.py':SRC/'probe.py','data.jsonl':src},
            f'{gpu.PY} -B -u probe.py {gpu.BASE} {gpu.OLD} {REMOTE} {PIN} {CFG}')
        audit(d,items[:n])
def audit(d,items):
    stats=read(d/'stats.json');out=rows(d/'results.jsonl')
    assert stats['pin']==PIN and stats['updates']==0 and stats['n']==len(items)==len(out)
    from collections import defaultdict
    s=defaultdict(list);loss=defaultdict(list)
    for x,y in zip(items,out,strict=True):
        assert x['id']==y['id'] and y['targets'][-1]==151645
        for k,v in y['loss'].items():
            assert len(v)==len(y['targets'])
            loss[k].append(statistics.mean(v))
        for t,z in zip(x['tests'],y['tests'],strict=True):
            assert all(z[k]==v for k,v in t.items() if k!='messages')
            key=z['mode']+('' if z['draft']=='none' else '_right' if z['draft']==z['truth'] else '_wrong')
            s[key].append(int(z['pick']==z['correct']))
            s[key+z['truth']].append(int(z['pick']==z['correct']))
    result=dict(n=len(items),tests={k:[sum(v),len(v)] for k,v in s.items()},
        nll={k:statistics.mean(v) for k,v in loss.items()},wins={k:sum(a<b for a,b in zip(v,loss['public'])) for k,v in loss.items()})
    dump(d.parent/'verified.json',result)
    print(result,flush=True)
if __name__=='__main__':
    root=O/sys.argv[1]
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    dump(root/'window.json',dict(console=False,flags=subprocess.CREATE_NO_WINDOW))
    try:
        probe(root)
    except BaseException:
        dump(root/'status.json',dict(ok=False));raise
    dump(root/'status.json',dict(ok=True))
