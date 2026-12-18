from pathlib import Path
import copy,sys,torch
import engine as e
from task import read,write,rows,add,digest,split
RULE='备课时逐一核实旧题事实和当前题条件。向学生引用一道确有记录的旧题并说对作答结果，能联系时点明两题具体的相同或不同。不要猜测学生曾用的步骤或把两题条件混在一起。给一个有用的下一步。'
PAST='备课任务：从可见历史选一道文字条件明确的旧题。只记录题号、当时答对还是答错、由题面可证实的一条具体数学关系。不得猜测学生的做法。只写笔记，限50字。'
NOW='备课任务：只根据当前题的条件，明确各量分别代表什么，并给出一个可直接教给学生的数学步骤。不要直接算最终答案。只写笔记，限50字。'
ARMS=('plain','rule','both','past','now','split')
def notes(t,tag):
    old=tag.startswith('past')
    u=t['public'][1]['content']
    a,b=u.split('\n学情记录\n')
    hist,tail=b.split('\n预测诊断：')
    if tag.endswith('only'):
        text='学情记录\n'+hist if old else a
    else:text=a+'\n学情记录\n'+hist
    return [dict(role='system',content='你是小学数学教师。'+(PAST if old else NOW)),dict(role='user',content=text)]
def teacher(t,arm,bank):
    if arm=='plain':return t
    r=copy.deepcopy(t)
    reply=RULE
    if arm!='rule':
        old='past_only' if arm in ('past','split') else 'past_all'
        new='now_only' if arm in ('now','split') else 'now_all'
        reply+='\n以下为待核查的备课笔记，有误则忽略。不要提到笔记。\n旧题笔记：'+bank[t['i'],old]+'\n当前题笔记：'+bank[t['i'],new]
    r['public'][0]['content']+='\n'+reply
    return r
@torch.no_grad()
def plan(ts,tag):
    msgs=[notes(t,tag) for t in ts];ps=[e.op.ids(e.tok,z) for z in msgs]
    x,m=e.pack(ps)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        ar=e.net.generate(x,attention_mask=m,max_new_tokens=96,do_sample=False,use_cache=True,pad_token_id=e.tok.eos_token_id)
    res={}
    for t,u,p,v in zip(ts,msgs,ps,ar[:,x.shape[1]:].tolist(),strict=True):
        y=v[:next((j+1 for j,w in enumerate(v) if w in (151645,151643)),len(v))]
        s=e.tok.decode(y,skip_special_tokens=True)
        add(e.O/'notes.jsonl',dict(i=t['i'],tag=tag,public=u,prompt=p,tokens=y,text=s))
        res[t['i'],tag]=s
    print(tag,len(ts),flush=True)
    return res
def run():
    m=read(e.D/'manifest.json')
    assert __debug__ and m['stage']==sys.argv[1] and m['lr']==0 and m['parent']==e.WEIGHT
    for k,h in m['files'].items():assert digest(e.D/k)==h
    e.load();e.restore(e.START)
    tr=rows(e.D/'train.jsonl');panel=rows(e.D/'panel.jsonl')
    assert len(panel)==36 and len(tr)==16
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in tr+panel)
    if m['kind']=='probe':
        pred=e.infer(tr,'original',limit=192,bs=16)
        assert [r['tokens'] for r in pred]==[r['tokens'] for r in rows(e.D/'ref.jsonl')]
        test=panel[:12];arms=['split']
    else:
        assert m['kind']=='trial'
        test=panel;arms=list(ARMS)
    for j in range(0,len(test),12):
        group=test[j:j+12];bank={}
        for tag in ['past_all','past_only','now_all','now_only']:bank.update(plan(group,tag))
        for tag in arms:
            current=[teacher(t,tag,bank) for t in group]
            for t,r in zip(group,current,strict=True):
                assert r['public'][1:]==t['public'][1:]
                add(e.O/'teacher.jsonl',dict(i=t['i'],tag=tag,public=r['public']))
            e.infer(current,tag,limit=192,bs=12)
        print('FINISHED',j+12,flush=True)
    e.audit(e.START,True)
    assert all(v.grad is None for v in e.net.parameters())
    write(e.O/'done.json',dict(worker=digest(__file__),frozen=True,plan_batch=12,teacher_batch=12,hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
