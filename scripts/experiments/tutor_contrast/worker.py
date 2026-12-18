"""Frozen model: first derive three teaching notes, then use them only in teacher validation."""
from pathlib import Path
import sys,torch,copy
import engine as e
from task import rows,read,digest,write,add
def prompts(r,mode):
    p,n=r['positive'],r['negative']
    if mode=='flip':p,n=n,p
    content='例题：'+r['problem']+'\n有效片段：'+p
    if mode!='single':content+='\n失误片段：'+n
    return [dict(role='system',content='你是小学数学教研员。请从课堂片段提炼一条可用于其他题的备课经验。只写给老师看。'),
        dict(role='user',content=content+'\n请概括可复用的数量关系、适用条件和容易误用的情形。不要重复原题数字、人物、题号，不要对学生讲话。限80字。')]
def material(t,s):
    if not s:return t
    r=copy.deepcopy(t)
    r['public'][0]['content']+='\n备课参考（仅供教师核查，不是学生历史；不适用时忽略，不能引用原文）：'+s
    return r
def run(stage):
    m=read(e.D/'manifest.json')
    assert __debug__ and stage==m['stage'] and m['lr']==0
    for name,h in m['files'].items():assert digest(e.D/name)==h
    orig=Path('../../tutor_continuation_20261216_r1')
    for j,h in m['origin'].items():assert digest(orig/f'cycle0{j}/result/live_train.jsonl')==h
    e.START=orig/'cycle03/result/live';e.WEIGHT=m['parent'];e.CONFIG=m['config']
    e.load();e.restore(e.START)
    src=rows(e.D/'source.jsonl');test=rows(e.D/'targets.jsonl');tr=rows(e.D/'train.jsonl')
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in tr+test)
    if m['kind']=='probe':
        pred=e.infer(tr,'original',limit=192,bs=16)
        reference=rows(orig/'cycle03/result/live_train.jsonl')[:16]
        assert [v['tokens'] for v in pred]==[v['tokens'] for v in reference]
        tasks=[]
        for r in src:
            for mode in ['single','pair','flip']:
                t=copy.deepcopy(tr[0]);t['public']=prompts(r,mode)
                tasks.append((r['i'],mode,t))
        ps=[e.op.ids(e.tok,z['public']) for _,_,z in tasks]
        x,mask=e.pack(ps)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            yy=e.net.generate(x,attention_mask=mask,max_new_tokens=144,do_sample=False,pad_token_id=e.tok.eos_token_id,use_cache=True)
        for (i,mode,t),p,ids in zip(tasks,ps,yy[:,x.shape[1]:].tolist(),strict=True):
            ids=ids[:next((l+1 for l,w in enumerate(ids) if w in [151645,151643]),len(ids))]
            add(e.O/'skills.jsonl',dict(i=i,mode=mode,public=t['public'],prompt=p,tokens=ids,text=e.tok.decode(ids,skip_special_tokens=True)))
        print('NOTES',len(tasks),flush=True)
    else:
        skills={(x['i'],x['mode']):x['text'] for x in rows(e.D/'skills.jsonl')}
        order=[t['i'] for t in src]
        for arm in ['plain','general','single','pair','flip','swap']:
            current=[]
            for t in test:
                i=t['source']
                if arm=='plain':cue=''
                elif arm=='general':cue='先核实题目条件、数量关系和运算方向。逐步核对每个式子的含义，避免把别题中的数字、做法或结论照搬。'
                elif arm=='swap':cue=skills[order[(order.index(i)+1)%len(order)],'pair']
                else:cue=skills[i,arm]
                v=material(t,cue)
                assert t['public'][1:]==v['public'][1:]
                add(e.O/'teacher.jsonl',dict(arm=arm,i=t['i'],public=v['public'],cue=cue))
                current.append(v)
            e.infer(current,arm,limit=192,bs=12)
    e.audit(e.START,True)
    assert all(p.grad is None for p in e.net.parameters())
    write(e.O/'done.json',dict(worker=digest(__file__),frozen=True,hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run(sys.argv[1])
