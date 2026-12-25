"""Offline binding of V4 public cards and independent natural first answers."""
from .prepare import many,save,get,pack,write,sha,digest,MODEL,URL
from pathlib import Path
from datetime import datetime
import csv,json,random,re,sys

B=Path('outputs/pa_opsd')
RAW=B/'raw_v4_420_20261223_r1'
CL=B/'sft_foundation23_20261223_r1'
V4=B/'teaching_v4_sft420_20261223_r1'
IC=B/'ic_pair_20261223_r1'
PREFIX=B/'live_harness_20261222_r1/pool01/dev.jsonl'
DOC=Path('docs/LongTutor_V4金标与教学事实核验方案.md')
CAP=1000

def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def qid(s):
    return int(re.match(r'\[(\d+)\]',s).group(1))

def date(s):
    return datetime.fromisoformat(s.rsplit('时间: ',1)[1].splitlines()[0])

def unpack(row):
    history,tail=row['messages'][1]['content'].removeprefix('### INTERACTION HISTORY\n').split('\n\n### CURRENT QUESTION\n')
    return tail.split('\n\n### MEMORY QUERIES\n')[0],re.split(r'\n\n(?=\[\d+\]\n)',history)

def card(row):
    question,body=row['public'][1]['content'].removeprefix('当前题\n').split('\n学情记录\n')
    return question,json.loads(body.splitlines()[0])

def event_cards(x):
    return [dict(pos=p,text=t) for p,t in zip(x['原始历史位置'],x['可引用历史'],strict=True)]

def bind(out):
    inp=dict(paired=RAW/'pair04/paired.csv',raw=RAW/'e4_formal/result/responses.jsonl',
             clean=CL/'v4cycle02e4_formal/result/responses.jsonl',cal=CL/'v4read01/public.jsonl',
             old=IC/'report01/rows.jsonl',prefix=PREFIX,detail=CL/'mathPair01/paired.csv')
    for group,base in [('raw',RAW/'pack02/init'),('clean',V4/'pack01/v4')]:
        for f in ['dev','sft420']:inp[group+f]=base/(f+'.jsonl')
    weights={'cal':V4/'release01/SFT420-teaching-v4/adapter/adapter_model.safetensors',
             **{k:inp[k].parent/'adapter/adapter_model.safetensors' for k in ('raw','clean')}}
    adapters={k:sha(f) for k,f in weights.items()}
    assert adapters['cal'].startswith('8618589c') and adapters['raw'].startswith('8cb3ddcd') and adapters['clean'].startswith('72d4059a')
    for g in ('raw','clean'):
        assert sha(inp[g])==get(RAW/'pair04/verified.json')['results']['e4'][g]['sha']
    assert sha(inp['cal'])==get(CL/'v4read01/verified.json')['public']
    d={k:many(p) for k,p in inp.items() if p.suffix=='.jsonl'}
    assert len(d['rawsft420'])==420 and len(d['rawdev'])==140
    split={}
    for sp in ('sft420','dev'):
        rows=d['raw'+sp]
        for x,y in zip(rows,d['clean'+sp],strict=True):
            assert all(x[k]==y[k] for k in ('id','prediction','public'))
            assert [m['role'] for m in x['public']]==['system','user']
        students=[x['id'].split('||')[0] for x in rows]
        assert len(set(students))==len(students)
        split[sp]=(set(students),{qid(card(x)[0]) for x in rows})
    assert not any(a&b for a,b in zip(*split.values()))
    assert len(split['dev'][1])==92
    matches={(t['示范'],int(t['开发行'])):t for t in csvrows(inp['paired']) if t['轮次']=='4'}
    prev=csvrows(inp['detail'])
    old=[t for t in d['old'] if t['arm']=='full']
    long={x['sample_id']:x for x in d['prefix']}
    assert len(matches)==280 and len(old)==len(prev)==len(long)==140
    rows=[];prefixes=[];diff=[];same=0
    for i,x in enumerate(d['rawdev'],1):
        key=x['id']; q,visible=card(x); v=event_cards(visible); t=old[i-1];w=prev[i-1]
        current,prefix=unpack(long[key])
        assert t['i']==i==int(w['序号']) and t['id']==key and current==q==t['question']
        assert t['history']==visible['可引用历史'] and t['positions']==visible['原始历史位置']
        assert len(prefix)==199 and all(date(z)<=date(q) for z in prefix)
        assert all(1<=a['pos']<=199 and a['text']==prefix[a['pos']-1] for a in v)
        same+=sum(date(z)==date(q) for z in prefix)
        assert d['cal'][i-1]['public']==x['public']
        prefixes.append(dict(i=i,id=key,current=q,prefix=prefix))
        for name in ('cal','raw','clean'):
            row=d[name][i-1]; text=row['content']; tok=row['tokens']
            assert key==row['id'] and row['prediction']==x['prediction'] and row['prompt']==d['cal'][i-1]['prompt']
            assert row['stopped'] and tok[-1] in [151643,151645] and not {151643,151645}.intersection(tok[:-1])
            assert 1<len(tok)<=384 and text.strip()
            data=dict(i=i,id=key,qid=qid(q),arm=name,current=q,card=visible,reply=text,n=len(tok),eos=tok[-1],
                      prompt=digest(row['prompt']),prediction=x['prediction'],source=sha_key(row))
            if name=='cal':
                assert text.startswith(t['reply']) and text==w['首轮首答']
                if text!=t['reply']:diff.append(i)
                data.update(history_ref=t['history_ref'],note=t['history_note'],audit=t['audit'],blind=t['blind'],
                            old=t['old'],v2=t['new'],history2=t['h'],old_same=text==t['reply'])
            else:
                z=matches[name,i]
                assert z['ID']==key and z['首答']==text and int(z['词元数'])==len(tok) and z['正常停止']=='True'
                data.update(content=float(z['Content']),history_util=int(z['历史']))
                if name=='clean':
                    assert text==w['第四轮首答']
                    data.update(prior={k:v for k,v in w.items() if k.startswith('第四轮') and '首答' not in k})
            rows.append(data)
    assert diff==[15,62,67,76,113,115]
    write(out/'prefix.jsonl',prefixes);write(out/'panel.jsonl',rows)
    save(out/'status.json',dict(input={k:[str(p),sha(p)] for k,p in inp.items()},adapters=adapters,
        filled=diff,same_time=same,public=420,train=420,n_dev=140,q_dev=92,fit_q=len(split['sft420'][1]),
        hashes={n:sha(out/n) for n in ['panel.jsonl','prefix.jsonl']},code=sha(Path(__file__)),
        groups={g:dict(EOS=sum(x['arm']==g for x in rows),empty=0,cut=0,max=max(x['n'] for x in rows if x['arm']==g)) for g in adapters}))
    print('validated',len(rows),len(prefixes),adapters)

def sha_key(row):
    return digest([row['id'],row['prompt'],row['tokens'],row['content']])

def prompts():
    common,hist,extra,math=re.findall(r'~~~text\n(.*?)\n~~~',DOC.read_text(encoding='utf8'),re.S)
    concise='所有引用使用不超过25字的最短连续原文，不能用省略号代替。不要改写算式。每条依据不超过45字。'
    return {'h':common+'\n'+hist+'\n'+concise+"""
CARD.events 的 pos 才是原始位置，不能填题号。把[编号]视为旧题线索，若只是当前题编号不能当作过往。统计不能证明具体解法。只提过往做题也要列 event。仅一句“做得很棒”随具体旧题视为答对，若未提具体旧题的普通鼓励则排除。单独拆分时间词。建议“试试分类”不等于曾经分类。断言掌握、熟练、很快、上次也这样算过，若无过程证据一定单列 inference。相似题的不同人物、单位、目标或数量不能混为一题。对同一题的一次引用给一条 links，包括纯鼓励，无迁移时 step 填空串。""",
            'm':common+'\n'+math+'\n'+concise+"""
scored 时 score 必须填整数且 checks 非空。若发现明确错误，至少一个 verdict=error 且 score<=3；未证实错误不要记 error。请逐条检查方向、变化后的基数、单位和隐藏的先后关系；“只要”“就是”也要核完整充分条件。若数学说法与正确结论不同，保留原句比对。提问不能预设错误关系。旧题正误与学生做法归属不影响数学分。部分引导无需给出完整条件，除非声称是充分判据。每个独立求解目标给一条 parts，id 从1连续编号。yes 须附引文。仅说“算一下”而无具体运算或目标不算可执行。""",
            'prefix':common+'\n'+extra}

def build(task,x):
    q=x['current'].split('知识点:')[0].strip()
    card=x['card']
    if task=='h':
        data=dict(QUESTION=q,NOW=date(x['current']).isoformat(),CARD=dict(events=event_cards(card),
           stats={k:v for k,v in card.items() if k.startswith(('分层统计','距最近'))}),MODEL=x['reply'])
    else:
        data=dict(QUESTION=q,HISTORY=[z.split('知识点:')[0].strip() for z in card['可引用历史']],MODEL=x['reply'])
    return data

def freeze(out,fr,extra=None):
    status=get(fr/'status.json')
    assert all(sha(fr/n)==h for n,h in status['hashes'].items())
    templates=prompts();jobs={};panel=[]
    def add(task,args,tag):
        messages=[dict(role='system',content=templates[task]),dict(role='user',content=pack(args))]
        uid=digest(messages)
        jobs.setdefault(uid,dict(uid=uid,task=task,messages=messages,tag=tag))
        return uid
    for x in many(fr/'panel.jsonl'):
        keys={}
        for task in ['h','m']:
            if x['arm']=='cal' and task=='m' and not(x['audit']['label']=='error' or x['audit']['math_control']):continue
            keys[task]=add(task,build(task,x),x['arm'] if x['arm']=='cal' else 'e4')
        panel.append(dict(i=x['i'],arm=x['arm'],keys=keys))
    if extra:
        for x in many(extra):
            u=add(x['task'],x['data'],'probe')
            panel.append(dict(i=x['i'],arm='probe',keys={x['task']:u},expect=x['expect']))
    todo=list(jobs.values());random.Random(42).shuffle(todo)
    write(out/'jobs.jsonl',todo);write(out/'keys.jsonl',panel);save(out/'prompts.json',templates)
    from collections import Counter
    tags=Counter(x['tag'] for x in todo);print(tags)
    files=[out/n for n in ['jobs.jsonl','keys.jsonl','prompts.json']]+[fr/'panel.jsonl',fr/'prefix.jsonl',fr/'status.json']
    if extra:files.append(extra)
    save(out/'config.json',dict(tags=tags,files={str(p):sha(p) for p in files},cap=CAP,seed=42,max_tokens=8192,
         temperature=0,model=MODEL,endpoint=URL,thinking='disabled',doc=sha(DOC),code=sha(Path(__file__)),bind=fr.name))
if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)==2:bind(out)
    else:freeze(out,out.parent/sys.argv[2],out.parent/sys.argv[3]/'probe.jsonl' if len(sys.argv)>3 else None)
