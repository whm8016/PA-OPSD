"""Copy the prior self-contained package and add only the optional writer and its export."""
from .common import *
from .focus_audit import PLAN_FOCUS
from .events import bank
def run(out,stage):
    cfg=load(pin(stage,root=NEW));base=load(pin(cfg['base'],root=NEW))
    root=NEW/cfg['base']/'delivery'
    assert sha(root/'manifest.json')==base['sha'] and all(sha(root/f)==h for f,h in base['files'].items())
    assert cfg['protocol']==sha(PLAN_FOCUS)
    assert cfg['writer']==sha(out/'code/focus_writer.py')
    sample=pin(stage,'samples.jsonl',NEW)
    assert sha(sample)=='24c8af0c6a105b3ef37b13f6e3dad768ae57866fe750add89f739090a9c857c7'
    checks=[r.split('\t') for r in read(out/'code/起点核验.tsv').strip().splitlines()]
    assert len(checks)==20 and all(len(x)==5 and all(x) for x in checks)
    by={(r['q'],r['plan']):r for r in rows(sample)}
    assert set(t[0] for t in checks)=={q for q,p in by}
    doc=['# 数学起点的逐题检查','','审阅者 Codex。先对照题干检查变量、方向和时刻，再查每个模板。下表固定先提示和列一步，只切换讲解起点。标签来自看过题目的单人复核，不能当作学生最需要的动作。原数学句和其他追问可查[全部 540 种](../'+stage+'/samples.jsonl)。','']
    cases=[]
    for q,o,c,l,risk in checks:
        doc.extend(['## 第 '+q+' 题','',re.sub(r'[\u200b-\u200f\ufeff]','',bank()[q]['body']),'','| 起点 | 复核依据 | 实际话术 |','|---|---|---|'])
        for k,name,reason in zip('OCL',['所求','条件','关系'],[o,c,l],strict=True):
            z=by[q,'H'+k+'XNF']
            doc.append(f"| {name} | {reason} | {z['body']} |")
        doc.extend(['','需注意'+risk+'。',''])
        cases.append(dict(q=q,quantity=o,condition=c,relation=l,caveat=risk))
    text(out/'逐题检查.md','\n'.join(doc))
    dump(out/'samples.jsonl',cases)
    dest=out/'delivery'
    pkg=dest/'longtutor_planning'
    pkg.mkdir(parents=True)
    for f in base['files']:
        if f not in ['longtutor_planning/__init__.py','README.md']:shutil.copyfile(root/f,dest/f)
    text(pkg/'__init__.py',read(root/'longtutor_planning/__init__.py')+'from .focus_writer import FocusHarness\n')
    shutil.copyfile(out/'code/focus_writer.py',pkg/'focus_writer.py')
    text(dest/'README.md',read(root/'README.md').rstrip()+'\n\n'+read(HERE/'起点接入.md').strip()+'\n')
    for f in pkg.glob('*.py'):
        code=read(f);compile(code,str(f),'exec')
        assert not any(k in code for k in ('REFERENCE','predictions','vllm','OPENAI','torch','score.json','choices03','dev_policy'))
    files={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    assert len(files)==len(base['files'])+1
    write(dest/'manifest.json',dict(**{k:v for k,v in load(root/'manifest.json').items() if k!='files'},prior=base['sha'],
         optional='FocusHarness',files=files))
    record=dict(sha=sha(dest/'manifest.json'),files=files,source=cfg['source'],stage=stage,prior=cfg['base'],release=base['release'],
         people=0,items=20,api=0,updates=0)
    write(out/'verified.json',record);print('optional writer',record['sha'])
