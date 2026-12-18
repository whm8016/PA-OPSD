from .pack import *
from ...tutor_repair.task import date,split,H
from ..lesson_rank.pack import FOLDERS
from datetime import datetime,timedelta
from decimal import Decimal
import json,re
SHIFT=timedelta(days=30)
FIELD='距最近相关作答天数'
VIEWS=('original','delay','calendar','gap','translation')

def later(s):
    return (datetime.fromisoformat(s)+SHIFT).isoformat(timespec='microseconds' if '.' in s else 'seconds')
def alter(x,kind):
    assert kind in VIEWS
    cur,card,tail=split(x)
    text=x['public'][1]['content']
    if kind in ('delay','calendar','translation'):
        text=text.replace('时间: '+date(cur)+'\n','时间: '+later(date(cur))+'\n',1)
    if kind=='translation':
        for i,s in enumerate(card[H]):
            assert s.count('时间: ')==1
            before=json.dumps(s,ensure_ascii=False)
            after=json.dumps(s.replace('时间: '+date(s),'时间: '+later(date(s))),ensure_ascii=False)
            assert before in text
            text=text.replace(before,after,1)
    if kind in ('delay','gap') and card[FIELD] is not None:
        before=json.dumps(card[FIELD]);after=format(Decimal(before)+30,'f')
        assert text.count('"'+FIELD+'": '+before+',')==1
        text=text.replace('"'+FIELD+'": '+before+',','"'+FIELD+'": '+after+',')
    msg=[x['public'][0],dict(x['public'][1],content=text)]
    now,c,policy=split(dict(public=msg))
    assert tail==policy and cur.replace(date(cur),date(now))==now
    dt=lambda a,b:datetime.fromisoformat(date(a))-datetime.fromisoformat(date(b))
    assert dt(now,cur)==(SHIFT if kind in ('delay','calendar','translation') else timedelta())
    for a,b in zip(c[H],card[H],strict=True):
        assert a==b.replace(date(b),date(a)) and dt(a,b)==(SHIFT if kind=='translation' else timedelta())
        assert dt(now,a).total_seconds()>0
    assert {k:v for k,v in c.items() if k not in (H,FIELD)}=={k:v for k,v in card.items() if k not in (H,FIELD)}
    if card[FIELD] is None:assert c[FIELD] is None
    else:assert abs(c[FIELD]-card[FIELD]-(30 if kind in ('delay','gap') else 0))<1e-10
    return msg

def run(out):
    out.mkdir()
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    original=read(BASE/'panel01/dev.jsonl')
    assert sha(BASE/'panel01/dev.jsonl')==load(BASE/'panel01/manifest.json')['files']['dev.jsonl']
    info={};cfg=[]
    for f in FOLDERS[:2]:
        arm=f.name
        raw=f/'generate/responses.jsonl'
        file=f/'adapter/adapter_model.safetensors'
        assert sha(raw)==load(PACK/'manifest.json')['sources'][arm]['dev']
        assert sha(file)==load(f/'generate/config.json')['adapter_sha256']
        for t,r in zip(original,read(raw),strict=True):
            assert (r['id'],r['prediction'],r['prompt'])==(t['id'],t['prediction'],t['prompt'])
        info[arm]=dict(sha=sha(file),cfg=sha(file.parent/'adapter_config.json'),raw=sha(raw))
        v=load(file.parent/'adapter_config.json');v['target_modules']=sorted(v['target_modules']);cfg.append(v)
    assert cfg[0]==cfg[1]
    for key in VIEWS:
        items=[]
        for x in original:
            public=alter(x,key);p=prompt(tok,public)
            if key=='original':assert p==x['prompt']
            items.append(dict(x,public=public,prompt=p))
        write(out/(key+'.jsonl'),items)
        print(key,sum(x['prompt']!=y['prompt'] for x,y in zip(items,original)),sum(len(t['prompt']) for t in items))
    save(out/'manifest.json',dict(views=VIEWS,models=info,seed=1216,lr=0,plan=sha(BASE/'时间干预约定.md'),
        files={f.name:sha(f) for f in out.iterdir()},code=sha(Path(__file__))))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
