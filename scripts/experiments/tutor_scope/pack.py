"""Construct natural supervision from the model's own spans. No reference column used."""
import re,sys,json
from datetime import datetime
from pathlib import Path
from tokenizers import Tokenizer
from ..tutor_handoff.pack import PACK,ROOT,load,rows,digest,salt,write,dump
from ..study_cards.lesson_rank.pack import TRAIN,FOLDERS,extract
TOK=Path('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
REF=re.compile(r'\[(\d+)\]')
ACTION=re.compile(r'先算|求出|求一求|算一算|写出|列出|列式|列一|画出|试着|想一想|算出|如果|已知|题目|观察|请你|第一步|[0-9]|[=×÷＋－]')
TIME=re.compile('刚才|刚刚|上次|刚做|刚学|那次|之前|前面|以前|过去|当时|以往')
WORDS=re.compile(TIME.pattern+'|那道|那题|上道|当初|掌握|做对|做过|表现|真棒|很棒|非常棒|还记得|那时候|上回|当初|熟练|学会|学过|遇到过|原来那|用过|那时|曾经|是不是也|跟那|和那|做得')
def clauses(text):
    i=0;ans=[]
    for m in re.finditer(r'[，。；！？!?：]+[”’）】」』]*\s*|\n+',text):
        head=text[:m.end()]
        if any(head.count(a)!=head.count(b) for a,b in [('（','）'),('“','”'),('(',')')]):continue
        if not text[i:m.end()].strip() or text[:m.end()].strip('，').strip() in ('小同学','同学','小朋友'):continue
        ans.append(text[i:m.end()]);i=m.end()
    if text[i:]:ans.append(text[i:])
    assert ''.join(ans)==text
    return ans

def parse(s):
    a=s.splitlines()
    return dict(q=a[0][1:-1],stamp=s.split('\n时间: ')[1].splitlines()[0],ok=s.endswith('正确'),
                topics=s.split('\n知识点: ')[1].splitlines()[0].split(', '),stem=s.split('\n知识点:')[0].split('\n',1)[1])
def card(pub):
    now,body=pub.split('\n学情记录\n')
    now=parse(now.split('\n',1)[1])
    notes=[parse(x) for x in json.loads(body.splitlines()[0])['可引用历史']]
    for t in notes:
        t['age']=(datetime.fromisoformat(now['stamp'])-datetime.fromisoformat(t['stamp'])).total_seconds()
        assert t['age']>0
    return now,notes

def document(x,i,arm):
    pub=x['public'][1]['content']
    now,old=card(pub);q=now['q']
    assert q==extract(x['public'])[0]
    text=x['texts'][arm]
    c=clauses(text)
    refs=[[k for k in REF.findall(t) if k!=q] for t in c]
    return dict(i=i,arm=arm,id=x['id'],q=q,stem=now['stem'],public=pub,text=text,c=c,refs=refs)

def anchors(d):
    h=[i for i,k in enumerate(d['refs']) if k]
    if not h:return []
    return [(j,k) for j in h for k,t in enumerate(d['c']) if k>h[-1] and ACTION.search(t)
            and len(t.strip())>=6 and not REF.search(t) and not TIME.search(t)]
def run(out):
    out.mkdir();base=load(PACK/'manifest.json');inputs={}
    for name,key in [('train','train'),('public','dev')]:
        f=PACK/(name+'.jsonl')
        assert digest(f)==base[key]
        inputs[name]=rows(f)
    train,dev=inputs.values()
    tok=Tokenizer.from_file(str(TOK))
    seen=[set() for _ in train]
    for folder in TRAIN:
        f=folder/'rollouts.jsonl'
        assert digest(f)==base['sources'][folder.name]['rollouts']
        records={r['id']:r for r in rows(f)}
        for r,x in enumerate(train):
            b=records[x['id']]
            prompt=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in x['public'])+'<|im_start|>assistant\n'
            assert tok.encode(prompt,add_special_tokens=False).ids==b['prompt'] and len(b['tokens'])<=192
            seen[r].add(tok.decode(b['tokens'],skip_special_tokens=True))
    assert all(seen[i]==set(t['texts']) for i,t in enumerate(train))
    a=[document(t,i,j) for i,t in enumerate(train,1) for j in range(len(t['texts']))]
    b=[document(t,i,0) for i,t in enumerate(dev,1)]
    previous=ROOT/'tutor_switch_20261216_r1/fit02/six.jsonl'
    import hashlib
    for x,y in zip(b,rows(previous),strict=True):
        assert x['id']==y['id'] and hashlib.sha256(x['text'].encode()).hexdigest()==y['hash'][0]
    assert len(set(x['id'].split('||')[0] for x in a+b))==560
    assert not set(t['q'] for t in a)&set(t['q'] for t in b)
    overlap=set(t['stem'] for t in a)&set(t['stem'] for t in b)
    a=[r for r in a if r['stem'] not in overlap]
    stems=sorted(set(t['stem'] for t in a),key=lambda s:salt('fold',1216,s))
    buckets={s:1+j%3 if j%5==0 else 0 for j,s in enumerate(stems)}
    pairs=[]
    for d in a:
        for h,k in anchors(d):
            pairs.append(dict(i=d['i'],arm=d['arm'],q=d['q'],fold=buckets[d['stem']],stem=d['stem'],pos=h,neg=k,
                              left=d['c'][h],right=d['c'][k]))
    write(out/'train.jsonl',a);write(out/'dev.jsonl',b);write(out/'pairs.jsonl',pairs)
    write(out/'blind.jsonl',[dict(i=x['i'],c=x['c']) for x in b])
    print(len(a),len(b),len(pairs),len(stems),len(overlap),[len(set(t['i'] for t in pairs if t['fold']==k)) for k in range(4)])
    dump(out/'done.json',dict(entry=digest(Path(__file__)),source=digest(PACK/'manifest.json'),plan=digest(out.parent/'预案.md'),
        overlap=len(overlap),hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
