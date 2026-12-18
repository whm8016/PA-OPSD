"""Align each correction to the first different token of the actual sampled response."""
from .panel import *
from os.path import commonprefix
from ...tutor_repair.task import facts, H, q
# Edited step only. Neither the handwritten continuation nor the generated tail is a target.
PAIRS={6:('加','减'),9:('1','7'),10:('4','2'),12:('=','+'),19:('3','2'),20:('4','2'),
       23:('6','4'),24:('货车','两'),29:(' =','0'),30:('4','7'),35:('第二','第一'),
       37:('2','8'),38:('8','7'),39:('6','7'),41:('3','4'),42:(' -',' +')}
def run(out):
    out.mkdir()
    source=BASE.parent/'tutor_replay_20261216_r1/input01/train.jsonl'
    assert digest(source)=='26d6d42cef4000d3f68a2c682513184d9746c61d5b0b4eba05027eca22bea78f'
    original=ORIG/'rollouts.jsonl'
    assert digest(original)==checked(BASE/'reach01')['raw']
    raw={r['id']:r for r in rows(original)}
    prompts={x['id']:x for x in rows(ORIG.parent/'panel01/train.jsonl')}
    assert digest(ORIG.parent/'panel01/train.jsonl')==checked(BASE/'anchors02')['sources'][0]
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    dev=rows(BASE/'panel01/dev.jsonl')
    rest=rows(BASE/'anchors02/train.jsonl')
    targets=[];repeat=0;changed=[]
    for i,x in enumerate(rows(source)):
        if i not in PAIRS:continue
        y=raw[x['id']]; nt=y['tokens']
        assert x['public']==prompts[x['id']]['public']
        assert prompt(t,x['public'])==x['prompt']==y['prompt']
        assert t.decode(nt)==x['original']
        prefix=t.decode(x['prefix'])
        cut,=[j for j in range(len(nt)) if t.decode(nt[:j])==prefix]
        a=x['edits'][1]
        n=len(commonprefix([nt[cut:],a]))
        assert n<len(a)
        k=cut+n
        pair=tuple(t.decode([z]) for z in [nt[k],a[n]])
        assert pair==PAIRS[i],(i,pair)
        new=nt[:k]+a[n:]
        assert new[:k]==nt[:k] and new[k]!=nt[k]
        assert t.decode(new)==prefix+t.decode(a) and x['texts'][1].startswith(t.decode(new))
        if nt[:cut]!=x['prefix']:changed.append(i)
        assert facts(x)[0]==x['q']
        train=dict(id=x['id'],q=x['q'],index=i,public=x['public'],prompt=x['prompt'],
            prediction=prompts[x['id']]['prediction'],context=nt[:k],tokens=a[n:],bad=nt[k],edit_start=cut,
            pair=pair,full=t.decode(new))
        targets.append(train)
        add(out/'train.jsonl',train)
    assert len(targets)==len(rest)==16
    assert len({x['id'].split('||')[0] for x in targets+rest+dev})==172
    assert len({x['q'] for x in targets+rest})==32
    assert not {x['q'] for x in targets+rest}&{x['q'] for x in dev}
    seen={q(h) for x in targets+rest for h in split(x)[1][H]}
    overlap=[i for i,x in enumerate(dev,1) if x['q'] in seen]
    total=sum(len(x['tokens']) for x in targets)
    print('raw decisions',len(targets),'tokens',total,'retokenizations avoided',changed,'current in history',overlap)
    write(out/'done.json',dict(code=digest(__file__),api=0,steps=0,changed=changed,total=total,overlap=overlap,
        sources=[digest(source),digest(original),digest(BASE/'anchors02/done.json')],hashes={'train.jsonl':digest(out/'train.jsonl')}))
if __name__=='__main__':run(BASE/sys.argv[1])
