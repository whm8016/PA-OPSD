"""Second-pass blind reading of continuations. Preserve all earlier and later text separately."""
from .common import *
from collections import Counter
import random
def run(out,mask,first):
    target=read(use(mask,'info.json'));links=rows(use(mask,'key.jsonl'))
    new=rows(use(target['stage'],'samples.jsonl'))
    old=rows(use(first,'samples.jsonl'))
    info=read(use(first,'info.json'))
    prefix=rows(use(info['source'],'samples.jsonl'))
    head={v['code']:v for v in rows(use(info['mask'],'key.jsonl'))}
    key=lambda v:(v['idx'],v['k'],v['arm'],v['label'])
    prev={key(v):v for v in old}
    full={key(v):v for v in new}
    short={key(v):v for v in prefix}
    assert len(prev)==96 and set(prev)==set(full)==set(short)
    assert all(full[k]['tokens'][:96]==short[k]['tokens'] for k in prev)
    mapping={v['code']:prev[key(v)] for v in links}
    groups=rows(use(mask,'samples.jsonl'))
    reviewed=[];newlinks=[];no=0
    rng=random.Random(12180228)
    for g in groups:
        options={}
        for code in rng.sample(list(g['answers']),len(g['answers'])):
            a=mapping[code];text=g['answers'][code]
            raw=a['text'].rstrip('\ufffd')
            assert text.startswith(raw)
            options[str(no)]=dict(prior=a['tag'],why=a['why'],head=raw,tail=text[len(raw):],text=text)
            for orig in links:
                if orig['code']==code:
                    newlinks.append(dict(orig,code=str(no)))
            no+=1
        reviewed.append(dict(no=g['no'],q=g['q'],question=g['question'],sentences=options))
    assert len(newlinks)==96 and no==target['different']
    lines(out/'tails.jsonl',reviewed)
    lines(out/'key.jsonl',newlinks)
    lines(out/'samples.jsonl',[dict(no=g['no'],q=g['q'],question=g['question'],given='',
            answers={k:v['text'] for k,v in g['sentences'].items()}) for g in reviewed])
    write(out/'info.json',dict(target,sha=sha(out/'samples.jsonl'),previous=first,scramble=12180228));print(no)
