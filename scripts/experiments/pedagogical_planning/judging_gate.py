"""Lock exactly one authorised Content ledger. No API entry point here."""
from .common import *
import random
def norm(t):return ' '.join(t.strip().split())
def expected(folder):
    p=F/folder
    names=load(BUNDLE/'manifest.json')['ids']
    inputs=[model_data()]+[rows(p/'result'/('dev_'+k+'.jsonl')) for k in ['ask','hint']]
    jobs=[];links=[]
    people=frozen()
    for i,items in enumerate(zip(*inputs,strict=True)):
        student=people[i]
        lookup={};idx={}
        for a,t in zip(ARMS,items,strict=True):
            assert names[i]==t['id']==student['id'] and t['prediction']==student['prediction']
            text0=norm(t['content'])
            if text0 not in lookup:
                jobs.append(dict(id=t['id'],arm=a,content=t['content']))
                lookup[text0]=len(jobs)
            idx[a]=lookup[text0]
        links.append(dict(id=student['id'],arms=idx))
    assert len(links)==140 and 1<=len(jobs)<=420
    return jobs,links
def inspect(folder):
    conf=load(SLOTS/'config.json')
    assert conf['source']==folder and conf['upstream']==SOURCE_ID
    assert conf['auth']==sha(AUTH) and conf['sha']==sha(legacy(folder,'return.tar'))
    assert conf['model']=='deepseek-v4-flash' and conf['endpoint']=='https://myai.bupt.edu.cn/llm-gw/v1'
    assert conf['cap']==420 and conf['retries']==0
    dry=load(pin('decision_dry01'))
    assert conf['code']==sha(SRC/'official_content.py')==dry['source']
    assert (conf['scorer'],conf['helper'],conf['gold'])==(dry['prompt'],dry['helper'],dry['gold'])
    jobs,links=expected(folder)
    assert rows(SLOTS/'jobs.jsonl')==jobs and rows(SLOTS/'samples.jsonl')==links and conf['unique']==len(jobs)
    seq=list(range(1,len(jobs)+1));random.Random(1218).shuffle(seq)
    assert seq==conf['order']
    return jobs,links,conf
def run(out,folder,technical,review):
    t=load(pin(technical));v=load(pin(review))
    assert t['passed'] and t['folder']==folder and t['generated']==280 and t['n']==420
    assert v['n']==140 and v['blind_locked'] and v['folder']==folder and v['api']==0
    assert load(pin('decision_gate01'))['accepted']
    assert load(SLOTS/'status.json')=={'status':'checked','requests':0}
    assert (Path(os.environ['LOCALAPPDATA'])/'OPSD/outputs/pa_opsd'/F.name/'content01').samefile(SLOTS)
    before=[f for f in F.glob('content*') if f.is_dir() and f.name!='content01']
    other=[f for f in SLOTS.resolve().parent.glob('content*') if f.is_dir() and f.name!='content01']
    assert not before and not other
    assert not list((SLOTS/'attempts').iterdir()) and not any((SLOTS/p).exists() for p in ['calls.jsonl','scores.jsonl','failed.jsonl','approved.json'])
    assert not list(SLOTS.glob('run*/pid.json'))
    assert (Path(os.environ['LOCALAPPDATA'])/'OPSD/credentials/bupt-eval.dpapi').is_file()
    jobs,links,cfg=inspect(folder)
    dump(out/'samples.jsonl',links)
    approval=dict(config=sha(SLOTS/'config.json'),auth=sha(AUTH),jobs=sha(SLOTS/'jobs.jsonl'),cap=420,retries=0)
    guard=dict(**approval,source=folder,tech=technical,review=review,student_count=len(links),unique=len(jobs),
           nominal=sum(bool(j['content'].strip()) for j in jobs),existing=0,api=0,
           time=now(),ledger_same_target=True,conditions=ARMS,model=cfg['model'],address=cfg['endpoint'])
    write(out/'verified.json',guard)
    # Receipt of the user's explicit 420-call grant. Never overwrite or repair an earlier receipt.
    write(SLOTS/'approved.json',approval)
    print(guard['nominal'],guard['existing'],guard['model'],guard['conditions'])
