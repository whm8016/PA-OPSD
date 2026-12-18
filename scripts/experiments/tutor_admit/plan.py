"""Natural same-question pairs; all filtering uses inputs only."""
from ..tutor_refresh.plan import *
from ..tutor_repair.task import date
from itertools import combinations
from collections import Counter
R=PRE.parent/'tutor_refresh_20261217_r1'
HERE=Path(__file__).parent
RULE='备课时逐一核实旧题事实和当前题条件。向学生引用一道确有记录的旧题并说对作答结果，能联系时点明两题具体的相同或不同。不要猜测学生曾用的步骤或把两题条件混在一起。给一个有用的下一步。'
ACT='记录只有对错，看不到当时的做法。把解题动作放到今天：先说旧题号和对错，再用“那道题给出……”只说一个题面条件。接着指出本题相似或改变的条件，最后只问一个本题能动笔回答的数学问题。旧题无关时坦白差别，不硬套。不要用“你当时……”推测步骤，问句也不能预设学生用过某种方法。'
HEADER='以下为别人的教学片段。只学习做法，不借用例子中的题号和内容。'
ARMS=['plain','rule','action','positive','block','pair']
def cards():
    bank=rows(A/'bank03/evidence.jsonl');source=rows(R/'fit01_in/train.jsonl')
    assert digest(A/'bank03/evidence.jsonl')==read(A/'bank03/receipt.json')['hashes']['evidence.jsonl']
    neg={};pos={};evidence=[]
    for i,j,stop in [(196,2,'比余数大。'),(404,3,'年龄的？')]:
        x,=[s for s in bank if s['i']==i]
        t,=[t for t in source if t['i']==i]
        f=R/'read01'/f'refresh_round{j}.jsonl'
        assert digest(f)==read(R/f'review{j}.json')['sha']
        v,=[z for z in rows(f) if z['id']==t['id']]
        assert v['prompt']==t['prompt']
        bad=v['content'][:v['content'].index(stop)+len(stop)]
        good=x['samples'][0]['text']
        if i==196:good=good[:good.index('？')+1]
        assert bad.split('。')[0]==good.split('。')[0]
        # Preserve exactly the same unique record, result and pre-existing wording.
        name='除法' if i==196 else '年龄'
        neg[i]=name+'·不可照做　'+bad
        pos[i]=name+'·可以借鉴　'+good
        evidence.append(dict(i=i,old=x['history'],q=elements(t)[0],positive=good,negative=bad,source=str(f.relative_to(R)),j=x['samples'][0]['j']))
    lines={'positive':list(pos.values()),'block':list(neg.values())+list(pos.values()),'pair':[k for i in pos for k in (neg[i],pos[i])]}
    assert Counter(lines['pair'])==Counter(lines['block'])
    body=dict(plain='',rule='\n'+RULE,action='\n'+RULE+'\n'+ACT)
    for arm,chunks in lines.items():
        body[arm]=body['action']+'\n'+HEADER+'\n'+'\n'.join(chunks)
    return body,evidence
def select():
    src=rows(R/'fit01_in/train.jsonl')
    all0=rows(PRE/'panel01/train.jsonl')
    for k in ['train','dev']:assert digest(PRE/'panel01'/f'{k}.jsonl')==read(PRE/'panel01/manifest.json')['files'][f'{k}.jsonl']
    used={t['i'] for j in (1,2,3) for t in read(PRE/f'fit01/result/live{j}_examples.json')}
    train=exposed([e for t in src for e in elements(t)])
    prev={x['i'] for x in rows(LAST/'trial01_in/panel.jsonl')}
    dev=exposed([elements(t)[0] for t in rows(PRE/'panel01/dev.jsonl')])
    fit=exposed([elements(t)[0] for t in all0 if t['i'] in used])
    pool=[t for t in all0 if t['i'] not in used|prev and not any(hits(e,train) or 'image_' in e for e in elements(t)) and facts(t)[1]|facts(t)[2] and not hits(elements(t)[0],dev)]
    panel=[];pairs=[]
    for cq in sorted(set(facts(t)[0] for t in pool),key=int):
        options=[]
        for t,u in combinations([t for t in pool if facts(t)[0]==cq],2):
            exclusive=[[q(e) for e in elements(x)[1:] if not hits(e,exposed(elements(y)[1:]))] for x,y in ((t,u),(u,t))]
            if not all(exclusive):continue
            shared=sum(len(elements(x))-1-len(z) for x,z in zip((t,u),exclusive))
            options.append(((shared,t['prediction']!=u['prediction'],t['i'],u['i']),t,u,exclusive))
        if not options:continue
        k,t,u,unique=min(options,key=lambda x:x[0])
        assert elements(t)[0].split('知识点')[0]==elements(u)[0].split('知识点')[0]
        panel.extend([t,u])
        pairs.append(dict(q=cq,ids=[t['i'],u['i']],private=unique,same_diagnosis=not k[1],seen=hits(elements(t)[0],fit)))
    assert len(pairs)==15 and len(panel)==30 and len({x['id'].split('||')[0] for x in panel+src})==38
    assert all(date(e)<date(elements(t)[0]) for t in panel for e in elements(t)[1:])
    return panel,pairs
def encode(t,tail,tok):
    msg=[dict(v) for v in t['public']];msg[0]['content']+=tail
    y=''.join('<|im_start|>'+z['role']+'\n'+z['content']+'<|im_end|>\n' for z in msg)+'<|im_start|>assistant\n'
    ids=tok.encode(y,add_special_tokens=False).ids
    if not tail:assert ids==t['prompt']
    return dict(t,public=msg,prompt=ids)
def run(o):
    o.mkdir();b=o.parent
    tok=Tokenizer.from_file(str(TOK));panel,pairs=select();body,evidence=cards()
    write(o/'arms.json',body);write(o/'pairs.json',pairs)
    write(b/(o.name+'_evidence.json'),evidence)
    replay=R/'fit01_in/replay.jsonl'
    assert digest(replay)==read(R/'fit01_in/manifest.json')['files'][replay.name]
    shutil.copyfile(replay,o/replay.name)
    for t in panel:
        assert not any(q(e) in ('1118','1033','2425','245') for e in elements(t))
        lens={}
        for name,tail in body.items():
            v=encode(t,tail,tok)
            assert v['public'][1:]==t['public'][1:]
            add(o/(name+'.jsonl'),v)
            lens[name]=len(v['prompt'])-len(t['prompt'])
        assert lens['pair']==lens['block']
    m=dict(stage=o.name.removesuffix('_in'),seed=1216,parent=read(b/'binding.json')['parent'],plan=digest(b/'预注册.md'),
      code={'worker.py':digest(HERE/'worker.py')},files={z.name:digest(z) for z in o.iterdir()},arms=ARMS,add_tokens=lens,n=30,limit=192,batch=12,steps=0,api=0)
    write(o/'manifest.json',m);print(lens,[(x['q'],x['ids']) for x in pairs])
if __name__=='__main__':run(Path(sys.argv[1]))
