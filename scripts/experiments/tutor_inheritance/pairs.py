"""Authentic X B Y -> X Y. Verify token provenance and prompt equality before any GPU use."""
from .panel import *
from ..tutor_branch.source import TOK,Tokenizer,truth,facts
from ..tutor_branch.paths import common
def run(o):
    o.mkdir()
    b=o.parent
    verified=read(PREV/'spans03/config.json')
    assert digest(PREV/'训练片段复核.json')==verified['choices']
    assert digest(PREV/'spans03/examples.jsonl')==verified['samples']
    parent=PRE/'phase03/result'
    ckpt=PRE/'weights04/live'
    h=hashfile(ckpt/'adapter_model.safetensors')
    assert h==read(parent/'live_receipt.json')['sha']==read(PREV/'probe01_in/manifest.json')['snapshots']['phase03']
    tok=Tokenizer.from_file(str(TOK))
    hist=rows(PREV/'paths01/labeled.jsonl')
    train=rows(PRE/'panel01/train.jsonl')
    dev=rows(PRE/'panel01/dev.jsonl')
    blocked=exposed([elements(t)[0] for t in dev])
    assert len(train)==68 and len(dev)==140
    assert {ids(t) for t in train}.isdisjoint({ids(t) for t in dev})
    assert digest(parent/'live_train.jsonl')==read(parent/'done.json')['hashes']['live_train.jsonl']
    originals={}
    for t,v in zip(train,rows(parent/'live_train.jsonl'),strict=True):
        assert v['id']==t['id'] and v['prompt']==t['prompt'] and v['prediction']==t['prediction']
        assert facts(t)[0]==t['current'] and not any(hits(s,blocked) for s in elements(t))
        add(o/'train.jsonl',t)
        originals[t['i']]=t,v
    pool=[];taken=set()
    for r in sorted(rows(PREV/'spans03/examples.jsonl'),key=lambda x:(x['q'],x['i'])):
        i=r['i']
        if i!=r['source'] or r['arm']!='phase03':continue
        t,v=originals[i]
        assert t['role']!='confirm' and t['current']==r['q'] and t['prompt']==r['prompt']
        assert key(i,v['content'])==r['case']==r['teacher_span']
        pre,tail=r['prefix'],r['step']
        bad=r['reject'][:-len(tail)]
        assert bad and tail and pre and r['reject']==bad+tail and bad[0]!=tail[0]
        raw=pre+bad+tail
        assert v['tokens'][:len(raw)]==raw and len(v['tokens'])-len(raw)<=1
        dec=lambda tokens:tok.decode(tokens,skip_special_tokens=False)
        assert dec(raw)==v['content']==dec(pre)+dec(bad)+dec(tail)
        assert dec(pre)==r['shared'] and dec(tail)==r['target'] and truth(t,v['content'])
        assert dec(pre+tail)==dec(pre)+dec(tail)
        # This is the original generation. The proposed target is not credited as a generated answer.
        before=[z for z in hist if z['i']==i]
        assert len(before)==7
        target=pre+tail
        visible=[z['arm'] for z in before if common(z['tokens'],target)>len(pre)]
        item=dict(i=i,id=t['id'],q=r['q'],source=r['case'],pre=pre,bad=bad,tail=tail,
             x=dec(pre),b=dec(bad),y=dec(tail),reason=r['why'],seen_first=visible,flag=r['kind'])
        add(o/'all.jsonl',item)
        if r['q'] in taken:continue
        taken.add(r['q'])
        pool.append(item)
        add(o/'pairs.jsonl',item)
    assert len(pool)==6 and len(rows(o/'all.jsonl'))==7
    assert [v['i'] for v in pool]==[21,259,48,102,95,220]
    cfg=dict(n=len(pool),selected=[v['i'] for v in pool],start=h,
        previous=digest(parent/'live_train.jsonl'),config=hashfile(ckpt/'adapter_config.json'),
        prefix=sum(len(v['pre']) for v in pool),removed=sum(len(v['bad']) for v in pool),labels=sum(len(v['tail']) for v in pool),
        tokenizer=digest(TOK),plan=digest(b/'短批约定.md'),entry=digest(__file__),files={f.name:digest(f) for f in o.iterdir()})
    write(o/'config.json',cfg)
    print(cfg['selected'],cfg['labels'],cfg['removed'],[v['seen_first'] for v in pool])
if __name__=='__main__':run(Path(sys.argv[1]))
