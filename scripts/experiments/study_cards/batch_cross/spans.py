"""Finalize the mathematical units of the next training set, without supervising old tails."""
from .panel import *
from ...tutor_repair.task import H,date,facts
from datetime import datetime

# Only continue within the archived local edit. Never import the remainder wholesale.
ENDS={6:'减3',9:'7 + 10',19:'2）',20:'22−14）是不是相当于错误减数的9倍',
      29:'0 = 1800',30:'741, 232, 和 868',35:'第一棒确定后',38:'7，a，1'}
def run(out):
    out.mkdir()
    prev=checked(BASE/'natural01')
    checked(BASE/'anchors02')
    old=ORIG/'rollouts.jsonl'
    edits=BASE.parent/'tutor_replay_20261216_r1/input01/train.jsonl'
    assert [digest(edits),digest(old)]==prev['sources'][:2]
    raw={x['id']:x for x in rows(old)}
    pool=rows(edits)
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    sizes={}
    for task,f in [('repair','natural01'),('keep','anchors02')]:
        total=0
        for x in rows(BASE/f/'train.jsonl'):
            x['task']=task
            i=x['index']
            y=raw[x['id']]
            cur,h,_=split(x)
            assert facts(x)[0]==x['q'] and prompt(tok,x['public'])==x['prompt']==y['prompt']
            assert all(datetime.fromisoformat(date(z))<datetime.fromisoformat(date(cur)) for z in h[H])
            k=len(x['context'])
            assert x['context']==y['tokens'][:k]
            if task=='repair':
                before=tok.decode(x['tokens'])
                after=ENDS.get(i,before)
                ed=pool[i]
                assert ed['id']==x['id'] and ed['texts'][1].startswith(tok.decode(x['context'])+after)
                if after!=before:
                    assert before.startswith(after) or after.startswith(before)
                    if before.startswith(after):
                        x['tokens']=next(x['tokens'][:n] for n in range(1,len(x['tokens'])) if tok.decode(x['tokens'][:n])==after)
                    else:
                        x['tokens']+=tok.encode(after[len(before):],add_special_tokens=False).ids
                    add(out/'changes.jsonl',dict(index=i,before=before,after=after))
                x['full']=tok.decode(x['context']+x['tokens'])
                assert x['full']==tok.decode(x['context'])+after
                assert tok.decode(x['tokens'])==after and x['bad']==y['tokens'][k]!=x['tokens'][0]
            else:
                assert y['tokens'][k:k+len(x['tokens'])]==x['tokens'] and tok.decode(x['tokens'])==x['target']
            assert len(x['prompt'])+k+len(x['tokens'])<32768
            add(out/(task+'.jsonl'),x)
            total+=len(x['tokens'])
        sizes[task]=total
    assert len(rows(out/'changes.jsonl'))==len(ENDS)
    print(sizes)
    write(out/'done.json',dict(entry=digest(__file__),api=0,steps=0,sizes=sizes,
        sources=[digest(BASE/j/'done.json') for j in ('natural01','anchors02')],hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
