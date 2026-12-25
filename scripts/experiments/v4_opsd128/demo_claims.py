"""Locate the supervision signal for past-result statements in the 128 fixed targets."""
from collections import Counter
import csv,re,random,sys
from pathlib import Path
from .polarity import compact, card
from .train import read,rows,sha,dump


def prepare(out,version='revised'):
    assert version in ('original','revised')
    base=out.parent/'materials03'
    fit=rows(base/'fit.jsonl')
    assert read(base/'manifest.json')['fit']==sha(base/'fit.jsonl') and len(fit)==128
    assert sum(len(v['full']) for v in fit)==21153
    assert read(base/'manifest.json')['audit']==sha(base/'audit.jsonl')
    audit=rows(base/'audit.jsonl')
    assert all(x['id']==y['id'] and x['content']==y['revised'] for x,y in zip(fit,audit,strict=True))
    items=[dict(id=x['id'],i=i,response=compact(audit[i-1][version]),history=card(x)) for i,x in enumerate(fit,1)]
    files={p.as_posix():sha(p) for p in (base/'fit.jsonl',base/'audit.jsonl')}
    for part in (1,2):
        folder=out/str(part)
        folder.mkdir()
        sequence=list(items)
        random.SystemRandom().shuffle(sequence)
        rendered=[]
        for i,x in enumerate(sequence,1):
            label=f'{i:03d}'
            x['slot'+str(part)]=label
            history=[str(n)+' '+t[-2:]+' '+compact(t.split('知识点:')[0]) for n,t in enumerate(x['history'],1)]
            rendered.append('\n'.join(['# '+label,*history,'回复 '+x['response']]))
        for i in range(0,128,8):
            p=folder/f'view_{i//8+1:02d}.txt'
            p.write_text('\n\n'.join(rendered[i:i+8]),'utf8')
            files[p.as_posix()]=sha(p)
    dump(out/'mapping.json',items)
    files[(out/'mapping.json').as_posix()]=sha(out/'mapping.json')
    dump(out/'plan.json',dict(n=128,version=version,files=files,code=sha(Path(__file__)),api=0))


def collect(out,name):
    root=out.parent
    d=root/name
    version=read(d/'plan.json').get('version','revised')
    assert version in ('original','revised')
    source=read(d/'plan.json')['files']
    assert all(sha(Path(key))==v for key,v in source.items())
    items=read(d/'mapping.json')
    files={}
    for part in (1,2):
        p=d/str(part)/'verdict.tsv'
        files[str(p)]=sha(p)
        keys={x['slot'+str(part)]:x for x in items}
        for line in p.read_text('utf-8-sig').splitlines():
            label,code,loc,phrase=line.split('\t')
            x=keys.pop(label.zfill(3))
            assert code in ['T','F','W','R','N','U']
            if code=='N': assert loc==phrase=='-',line
            else:
                assert phrase!='-' and phrase in x['response'],(part,line,x['response'])
                if code!='U':
                    assert 1<=int(loc)<=len(x['history']),line
                    assert x['history'][int(loc)-1].endswith('错误' if code in 'WF' else '正确'),line
            x['v'+str(part)]=dict(decision=code,loc=loc,quote=phrase)
        assert not keys
    prior=root/'materials03/audit.jsonl'
    assert sha(prior)==read(prior.parent/'manifest.json')['audit']
    proof=rows(prior)
    checks=Counter()
    mismatched=[]
    examples=Counter()
    for x,y in zip(items,proof,strict=True):
        assert x['id']==y['id'] and x['response']==compact(y[version])
        a=x['v1'];b=x['v2']
        cls=a['decision'] if a['decision']==b['decision'] and a['loc']==b['loc'] else '?'
        if cls=='?':mismatched.append(x['i'])
        x['code']=cls
        checks[cls]+=1
        x['selected']=[(t['shown'],t['event'][-2:],t['topic_only']) for t in y['events']]
        x['mentions_wrong']=any(t[1]=='错误' for t in x['selected'])
        if x['mentions_wrong']:examples[cls]+=1
    checked=[]
    for k in 'ABCDE':
        payload=root/(k+'_full01_gpu')/'payload/fit.jsonl'
        if payload.exists():
            assert sha(payload)==read(payload.parent/'bind.json')['sha']['fit.jsonl']
            assert all(t['id']==x['id'] and t['content']==x['revised'] for t,x in zip(rows(payload),proof,strict=True))
            checked.append(k)
    def counts(key):
        def find(x,sign):return re.findall('[做答算]'+sign,x[key])
        return {sign:dict(rows=sum(bool(find(x,sign)) for x in proof),
                  occurrences=sum(len(find(x,sign)) for x in proof)) for sign in '对错'}
    dump(out/'decisions.json',items)
    with (out/'示范中的正误陈述.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['训练行','判定','证据位置1','引文1','证据位置2','引文2','指定旧题（卡内位置、记录、仅题意）','正文'])
        for x in items:
            writer.writerow([x['i'],x['code'],x['v1']['loc'],x['v1']['quote'],x['v2']['loc'],x['v2']['quote'],
                             str(x['selected']),x['response']])
    result=dict(n=len(items),version=version,checked_clean_payloads=checked,agreed=checks,disagreements=mismatched,selected_wrong=examples,
                original=counts('original'),clean=counts('revised'),sources=files,data=sha(out/'decisions.json'),
                code=sha(Path(__file__)),api=0)
    dump(out/'verified.json',result)
    print(checks,mismatched,examples)


if __name__=='__main__':
    {'prepare':prepare,'collect':collect}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
