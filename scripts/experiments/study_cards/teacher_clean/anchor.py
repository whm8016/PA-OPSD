"""Local-only analysis of replacing teacher's generic cue. No grading entry."""
from .panel import root,it,read,sha,obj,dump,prompt,line,here,pk,diagnosis,src,base
import sys,random,shutil
from .audit import check
items=base/'structure420_20261219_r1/release/teacher_only/items.jsonl'
def build(dest,source):
    init=source/'plan.json';m=obj(init)
    assert check(source)==obj(root/'audit01.json')
    cases=read(source/'cases.jsonl')
    tasks={(x['i'],x['arm']):x for x in read(source/'tasks.jsonl')}
    new=[]
    for x in cases:
        i=x['row'];z=it[x['qid']]
        cue=pk[x['sample_id']]['private']
        original=tasks[i,x['slots']['M']]['chat']
        start='\n数学切入点：'
        old=start+cue+'\n'
        block=start+'要求的是'+z['goal']+'。'+z['step']+'。\n'
        text=original[1]['content']
        assert text.count(old)==1 and z['goal'] and z['step']
        chat=[original[0],dict(role='user',content=text.replace(old,block))]
        assert chat[1]['content'].replace(block,old)==text and chat!=original
        new.append(dict(i=i,arm='T',chat=chat,prompt=prompt(chat)))
        line(dest/'cases.jsonl',dict(x,slots={'T':'T'},before=cue,after=block))
    random.Random(42).shuffle(new)
    for t in new:line(dest/'tasks.jsonl',t)
    files=m['files']|{str(f):sha(f) for f in [init,items,here/'anchor.py']}
    m.update(files=files,tasks=sha(dest/'tasks.jsonl'),cases=sha(dest/'cases.jsonl'),arms=['T'],n=len(new),cap=0,primary='Offline inspection only. Follow-up after reading 8 outputs; no selection by grade.',max_prompt=max(len(x['prompt']) for x in new))
    dump(dest/'plan.json',m)
    dump(dest/'diagnosis.json',diagnosis(dest,m['rows']))
def audit(dest):
    plan=obj(dest/'plan.json')
    srcs=root/'plan01'
    assert check(srcs)==obj(root/'audit01.json') and plan['n']==54 and plan['cap']==0
    assert sha(dest/'tasks.jsonl')==plan['tasks'] and sha(dest/'cases.jsonl')==plan['cases']
    targets={x['row']:x for x in read(srcs/'cases.jsonl')}
    data=read(dest/'tasks.jsonl')
    assert {x['i'] for x in data}==set(targets) and len(data)==54
    originals={(x['i'],x['arm']):x for x in read(srcs/'tasks.jsonl')}
    for x in data:
        i=x['i'];r=targets[i];v=it[r['qid']]
        ori=originals[i,r['slots']['M']]['chat'];new=x['chat']
        assert new[0]==ori[0] and x['arm']=='T' and prompt(new)==x['prompt'] and len(x['prompt'])+192<=32768
        a,b=ori[1]['content'].split('\n数学切入点：')
        tail=b.split('\n',1)[1]
        assert new[1]['content']==a+'\n数学切入点：要求的是'+v['goal']+'。'+v['step']+'。\n'+tail
    return dict(plan=sha(dest/'plan.json'),n=54,updates=0,api=0)
if __name__=='__main__':
    out=root/sys.argv[1];out.mkdir()
    build(out,root/'plan01')
    proof=audit(out)
    dump(root/(sys.argv[2]+'.json'),proof)
    print(proof)
