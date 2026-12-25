"""Read only. Link four rounds of archived answers to the identical public V4 events."""
from collections import Counter
from .v3_input import Path,sys,RAW,CL,get,many,sha,write,save,pack,digest,re,csvrows,event_cards,qid
from .v3_metrics import tab

# All literal hits enter the sheet, including questions and negations. No label follows from a match.
PATTERN=r'做对|答对|算对|解对'
EXTEND=r'全对|都对了|没错|没有错|答得对|做得对|答得很对|做得很对|完全正确|正确地|正确(?:作答|解答|解决|完成|算|做)|(?:做|答|算|解).{0,5}正确'
def scan(s):
    return [dict(start=m.start(),end=m.end(),text=m.group(0),context=s[max(0,m.start()-64):m.end()+22])
            for m in re.finditer(PATTERN+'|'+EXTEND,s)]

def src(name,epoch):
    if name=='raw':
        return RAW/f'e{epoch}_formal'/('result/generate/responses.jsonl' if epoch==1 else 'result/responses.jsonl')
    return CL/('v4read01/public.jsonl' if epoch==1 else f'v4cycle02e{epoch}_formal/result/responses.jsonl')

def create(out,bind):
    status=get(bind/'status.json')
    inputs=[bind/'panel.jsonl',bind/'prefix.jsonl',RAW/'pair04/paired.csv',RAW/'pair04/verified.json']
    assert all(sha(f)==status['hashes'][f.name] for f in inputs[:2])
    assert sha(inputs[2])==status['input']['paired'][1]
    quoted=csvrows(inputs[2])
    old=get(inputs[3])['results']
    cards={t['i']:t for t in many(inputs[0]) if t['arm']=='cal'}
    p={t['i']:t for t in many(inputs[1])}
    known={(t['示范'],int(t['轮次']),int(t['开发行'])):t for t in quoted}
    assert len(cards)==len(p)==140 and len(known)==len(quoted)==1120
    result=[]; count={}; candidates=[]
    for epoch in range(1,5):
        for name in ['raw','clean']:
            f=src(name,epoch)
            inputs.append(f)
            base=old[f'e{epoch}'][name]
            assert sha(f)==base['sha']
            rows=many(f);assert len(rows)==base['n']==140 and base['no_eos']==base['empty']==0
            counter=Counter()
            for i,r in enumerate(rows,1):
                v=cards[i];t=known[name,epoch,i]
                assert r['id']==p[i]['id']==v['id']==t['ID'] and t['题号']=='['+str(v['qid'])+']'
                assert r['prediction']==v['prediction'] and digest(r['prompt'])==v['prompt']
                y=r['content'];tokens=r['tokens']
                assert y==t['首答'] and y.strip() and 1<len(tokens)<=384 and len(tokens)==int(t['词元数'])
                # Raw round 1 predates the derived 'stopped' field. Check the actual EOS on every row.
                assert tokens[-1] in [151643,151645] and not {151643,151645}.intersection(tokens[:-1])
                assert r.get('stopped') is True or ('stopped' not in r and name=='raw' and epoch==1)
                matches=scan(y)
                vis=event_cards(v['card']);pref=p[i]['prefix']
                wrong=any(z['text'].endswith('错误') for z in vis)
                refs=list(map(int,re.findall(r'\[(\d+)\]',y)))
                explain=[]
                for a in vis:
                    text=a['text'];index=a['pos']
                    assert pref[index-1]==text
                    q=qid(text)
                    explain.append(dict(pos=index,q=q,numbered=q in refs,text=text,
                        occurrences=[[n,x[-2:]] for n,x in enumerate(pref,1) if qid(x)==q]))
                key=f'{name[0]}{epoch}-{i}'
                explicit=bool(re.search(PATTERN,y))
                content=float(t['Content']) if t['Content']!='nan' else None
                assert (content is not None)==(base['graded']==140)
                result.append(dict(key=key,i=i,arm=name,epoch=epoch,id=r['id'],qid=v['qid'],current=v['current'],
                   reply=y,n=len(tokens),eos=tokens[-1],content=content,events=explain,hit=matches,literal=explicit,wrong_visible=wrong))
                counter.update(dict(n=1,eos=1,wrong_visible=wrong,literal=explicit,literal_possible=wrong and explicit,
                       extended_only=not explicit and bool(matches),mention_wrong_id=any(t['numbered']and t['text'].endswith('错误') for t in explain),
                       recent_string=bool(re.search('刚才|刚刚',y)),number_string=bool(refs)))
                if matches:
                    candidates.append(dict(键=key,组别=name,轮次=epoch,行号=i,核心词=explicit,卡内有错题=wrong,命中=matches,可见事件=explain,首答=y))
            count[name+str(epoch)]=counter
    write(out/'rows.jsonl',result)
    tab(out/'candidates.csv',candidates)
    save(out/'status.json',dict(count=count,inputs={str(f):sha(f)for f in inputs},pattern=PATTERN,extended=EXTEND,
         code=sha(Path(__file__)),rows=sha(out/'rows.jsonl'),candidates=sha(out/'candidates.csv'),new_calls=0))
    for k,t in count.items():print(k,t)

if __name__=='__main__':
    out=Path(sys.argv[1]);create(out,out.parent/sys.argv[2])
