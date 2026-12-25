"""Reproduce the publicly visible prompt and build score requests without network or labels."""
from collections import Counter
from .v3_input import (Path,sys,get,save,write,many,digest,sha,RAW,V4,pack,build,event_cards,
                       date,qid,card)
from .v3_trace import src
from .v3_judge import check_freeze

TOKENIZER=Path('data/models/qwen2.5-7b-instruct-a09a354')
def load(directory=TOKENIZER):
    from tokenizers import Tokenizer
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    cfg=get(directory/'tokenizer_config.json')
    jinja=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    template=jinja.from_string(cfg['chat_template'])
    tok=Tokenizer.from_file(str(directory/'tokenizer.json'))
    limit=get(directory/'config.json')['max_position_embeddings']
    return tok,template,limit

def signed_inputs(x,generated,history,templates,resources,allow_legacy=False):
    """No call is made. Only pass the V4 deployment tuple, never a filled-in target."""
    if not __debug__:raise RuntimeError('Input verification must run with assertions enabled')
    assert set(x)=={'id','prediction','public'} and set(templates)>={'h','m'}
    assert x['id']==generated['id'] and generated['prediction']==x['prediction']
    messages=x['public']
    assert [z['role'] for z in messages]==['system','user']
    assert all(set(z)=={'role','content'} and z['content'].strip() for z in messages)
    tok,render,limit=resources
    prompt=render.render(messages=messages,add_generation_prompt=True)
    ids=tok.encode(prompt,add_special_tokens=False).ids
    assert ids==generated['prompt'] and len(ids)+384<=limit
    assert tok.decode(ids,skip_special_tokens=False)==prompt
    y=generated['tokens'];s=generated['content']
    assert 1<len(y)<=384 and s.strip() and y[-1] in (151643,151645)
    assert all(v not in (151643,151644,151645) for v in y[:-1])
    assert generated.get('stopped') is True or (allow_legacy and 'stopped' not in generated)
    decoded=tok.decode(y[:-1],skip_special_tokens=False)
    assert decoded.strip()==s and not any(mark in s for mark in ('<|im_start|>','<|im_end|>'))
    now,public_card=card(x); events=event_cards(public_card)
    assert len(history)==199 and len(set(z['pos'] for z in events))==len(events)
    assert all(type(z['pos']) is int and 1<=z['pos']<=199 and history[z['pos']-1]==z['text'] for z in events)
    times=[date(z)for z in history]+[date(now)]
    assert times==sorted(times)
    row=dict(current=now,card=public_card,reply=s)
    result={}
    for task in ['h','m']:
        obj=build(task,row)
        assert set(obj)==({'QUESTION','NOW','CARD','MODEL'} if task=='h'else {'QUESTION','HISTORY','MODEL'})
        msgs=[dict(role='system',content=templates[task]),dict(role='user',content=pack(obj))]
        result[task]=dict(uid=digest(msgs),messages=msgs)
    return dict(jobs=result,receipt=dict(prompt=digest(ids),prompt_tokens=len(ids),reply=digest(s),answer_tokens=len(y),
             eos=y[-1],trimmed=decoded!=s,visible=len(events),qid=qid(now)))

def replay(out,fr,trace):
    cfg,jobs=check_freeze(fr)
    base=out.parent/cfg['bind']
    prefix={r['id']:r for r in many(base/'prefix.jsonl')}
    templates=get(fr/'prompts.json')
    keys={(r['arm'],r['i']):r['keys'] for r in many(fr/'keys.jsonl') if r['arm']!='probe'}
    known={z['uid']:z['messages'] for z in jobs}
    inp=[fr/'config.json',base/'prefix.jsonl',trace/'rows.jsonl',RAW/'pack02/init/dev.jsonl',V4/'pack01/v4/dev.jsonl']
    data=many(inp[3])
    assert len(data)==len(prefix)==140 and data==many(inp[4])
    status=get(trace/'status.json')
    assert sha(inp[2])==status['rows']
    tr={r['key']:r for r in many(inp[2])}
    tok=load()
    entries=[];seen=set();shape={};sets=Counter()
    for name in ('raw','clean'):
        for epoch in range(1,5):
            f=src(name,epoch);inp.append(f)
            assert status['inputs'][str(f)]==sha(f)
            side=name[0]+str(epoch)
            arm=name if epoch==4 else 'cal' if side=='c1' else None
            group=[]
            for i,(x,g) in enumerate(zip(data,many(f),strict=True),1):
                k=side+'-'+str(i)
                assert tr[k]['reply']==g['content'] and tr[k]['id']==x['id']
                pr=prefix[x['id']]
                assert pr['i']==i and card(x)[0]==pr['current']
                v=signed_inputs(x,g,pr['prefix'],templates,tok,allow_legacy=side=='r1')
                keys_here=keys.get((arm,i),{})
                for task,uid in keys_here.items():
                    assert v['jobs'][task]['uid']==uid and known[uid]==v['jobs'][task]['messages']
                    seen.add(uid);sets[task]+=1
                entry=dict(key=k,compared=keys_here,**v['receipt'])
                group.append(entry)
            assert len(group)==140
            entries.extend(group)
            shape[side]=dict(n=len(group),max_prompt=max(t['prompt_tokens']for t in group),
                max_answer=max(t['answer_tokens']for t in group),trimmed=sum(t['trimmed']for t in group),
                eos=Counter(t['eos']for t in group))
    assert len(tr)==len(entries)==1120
    assert seen=={t['uid']for t in jobs if t['tag']!='probe'} and len(seen)==767
    assert all(len({t['prompt']for t in entries if t['key'].split('-')[1]==str(i)})==1 for i in range(1,141))
    inp.extend(TOKENIZER/f for f in ['tokenizer.json','tokenizer_config.json','config.json'])
    write(out/'entries.jsonl',entries)
    save(out/'status.json',dict(answers=len(entries),verified=len(seen),tasks=sets,receipt=sha(out/'entries.jsonl'),
         code=sha(Path(__file__)),inputs={str(p):sha(p) for p in inp},groups=shape,api=0))
    print(len(entries),sets,pack(shape))
if __name__=='__main__':
    out=Path(sys.argv[1]);replay(out,*(out.parent/k for k in sys.argv[2:]))
