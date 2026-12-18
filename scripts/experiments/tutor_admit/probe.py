from .plan import *
import json
GEN='必须带方括号原题号和当时正误，引用一条真实可见的旧记录。只按题面讲数学，不推断学生原来的解法。给当前题一个正确的起步提示。勿代答。只输出给学生的简短中文反馈。'
def cohort():
    ts=rows(PRE/'panel01/train.jsonl')
    ex=exposed([x for u in select()[0] for x in elements(u)])
    used={t['i'] for j in (1,2,3) for t in read(PRE/f'fit01/result/live{j}_examples.json')}
    older={t['i'] for t in rows(R/'fit01_in/train.jsonl')}
    keep=[t for t in ts if not any('image_' in x or hits(x,ex) for x in elements(t)) and t['i'] not in used and any(facts(t)[1:])]
    rd=random.Random(121704);rd.shuffle(keep);keep.sort(key=lambda x:x['i'] in older)
    seen=set();panel=[]
    for t in keep:
        if facts(t)[0] not in seen:panel.append(t);seen.add(facts(t)[0])
    assert len(panel)>=24
    return panel[:24]
def privileged(t,tail,tok):
    msg=[dict(x) for x in t['public']]
    if tail:msg[-1]['content']+='\n'+tail
    y=''.join('<|im_start|>'+z['role']+'\n'+z['content']+'<|im_end|>\n' for z in msg)+'<|im_start|>assistant\n'
    ids=tok.encode(y,add_special_tokens=False).ids
    if not tail:assert ids==t['prompt']
    return dict(t,public=msg,prompt=ids)
def skill(b,name):
    f=b/name/'answers.jsonl'
    assert digest(f)==read(f.parent/'done.json')['sha']
    r,=rows(f);assert r['ok']
    return r['value']['skill']
def run(o,source):
    b=o.parent;sk=skill(b,source);o.mkdir()
    ts=cohort();tok=Tokenizer.from_file(str(TOK))
    tails={'plain':'','generic':GEN,'skill':GEN+'\n备课经验：'+sk}
    write(o/'tails.json',tails)
    for k,tail in tails.items():
        for t in ts:add(o/(k+'.jsonl'),privileged(t,tail,tok))
    shutil.copyfile(b/'fit02_in/replay.jsonl',o/'replay.jsonl')
    m=dict(stage=o.name.removesuffix('_in'),seed=1216,parent=read(b/'fit02_in/manifest.json')['parent'],plan=digest(b/'自动经验验证.md'),
           code={'worker.py':digest(HERE/'frozen.py')},files={x.name:digest(x) for x in o.iterdir()},arms=list(tails),n=24,limit=192,batch=12,steps=0,api=0,source=source)
    write(o/'manifest.json',m);print([x['i'] for x in ts],sk)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
