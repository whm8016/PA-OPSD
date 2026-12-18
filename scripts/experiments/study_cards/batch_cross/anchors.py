"""Preserve the sampled IDs of verified mathematical clauses in old training rollouts."""
from .panel import *
from ...tutor_repair.task import H,q,facts
from datetime import datetime
from ...tutor_repair.task import date
CHOICE={
  "14": "被除数 = 17 × 49 + 最大余数",
  "25": "1260 = (边数 - 2) × 180",
  "41": "11 × 4 + 5",
  "42": " a 一定要大于7",
  "47": "5+5是不是大于8",
  "51": "但四个边的总长度是不变的",
  "149": "2019 = (除数 × 49 + 19) + 除数",
  "208": "最后的结果 = （15 × 7）+ 6",
  "251": " x + 3x = 32",
  "298": "今年他们俩一共是45减去5×2岁",
  "312": "先求出商和除数相乘的结果：$13 \\times 28$",
  "313": "先把575除以25",
  "316": "剩下的部分就全交给两个相等的底角去分担了",
  "369": "5 × 除数 + 除数 = 60",
  "370": "面积就等于它们相乘啦",
  "381": "再把它加上 2 就能算出"
}
def run(out):
    out.mkdir()
    p=ORIG.parent/'panel01/train.jsonl'
    f=ORIG/'rollouts.jsonl'
    assert digest(p)=='4ec7b738020f786867dfa92bb9bc012454ff8ce0f18560b8af895afdf7aa1009'
    assert digest(f)=='d9464115bfdaf69a6465572683a9e4b6ddc8cb021de3328491485868f388ae49'
    train=rows(p);raw=rows(f)
    assert len(train)==len(raw)==420
    dev=rows(BASE/'panel01/dev.jsonl')
    repair=rows(PIV/'panel01/train.jsonl')
    blocked={x['q'] for x in dev}
    pupils={x['id'].split('||')[0] for x in repair+dev}
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    pool=[];kept=[];total=0
    for i,(x,y) in enumerate(zip(train,raw,strict=True)):
        assert x['id']==y['id']
        cur,h,_=split(x)
        if x['id'].split('||')[0] in pupils or q(cur) in {v['q'] for v in repair}:continue
        if ({q(cur)}|{q(z) for z in h[H]})&blocked:continue
        if 'image_' in cur or not status(x,y['response'])['safe']:continue
        pool.append(q(cur))
        add(out/'pool.jsonl',dict(index=i,id=x['id'],q=q(cur),included=str(i) in CHOICE))
        if str(i) not in CHOICE:continue
        assert all(datetime.fromisoformat(date(z))<datetime.fromisoformat(date(cur)) for z in h[H])
        assert prompt(t,x['public'])==y['prompt']
        target=CHOICE[str(i)]
        ids=y['tokens']
        text=t.decode(ids)
        assert text.count(target)==1
        a=text.index(target);b=a+len(target)
        starts=[j for j in range(len(ids)) if t.decode(ids[:j])==text[:a]]
        ends=[j for j in range(1,len(ids)+1) if t.decode(ids[:j])==text[:b]]
        assert starts and ends,(i,target,starts,ends)
        lo,hi=max(starts),min(ends)
        assert t.decode(ids[lo:hi])==target and t.decode(ids[:hi])==text[:b]
        kept.append(q(cur));total+=hi-lo
        add(out/'train.jsonl',dict(id=x['id'],q=q(cur),index=i,public=x['public'],prediction=x['prediction'],
            prompt=y['prompt'],context=ids[:lo],tokens=ids[lo:hi],target=target))
    assert len(set(kept))==len(kept)==16
    print(len(pool),len(set(pool)),len(kept),total)
    write(out/'done.json',dict(sources=[digest(p),digest(f)],entry=digest(__file__),api=0,steps=0,tokens=total,
        hashes={f.name:digest(f) for f in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1])
