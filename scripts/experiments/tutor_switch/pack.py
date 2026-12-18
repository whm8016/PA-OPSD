"""Read only real, model-written trajectories. Build an anonymous training review."""
import sys
from pathlib import Path
from tokenizers import Tokenizer
from ..tutor_handoff.pack import rows,dump,load,digest,write,salt,question,ROOT
from ..study_cards.lesson_rank.pack import TRAIN,extract
from ..tutor_patch.clean import screened
from ..tutor_signal.score import Z,V,D
A=ROOT/'tutor_signal_20261216_r1'
S=ROOT/'tutor_spill_20261216_r1'
PACK=ROOT/'lesson_rank_20261216_r1/pack01'
TOK=Path('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')

def run(out):
    out.mkdir()
    src=load(PACK/'manifest.json')
    train=rows(PACK/'train.jsonl')
    dev=rows(PACK/'public.jsonl')
    assert src['train']==digest(PACK/'train.jsonl') and src['dev']==digest(PACK/'public.jsonl')
    assert len(set(r['id'].split('||')[0] for r in train+dev))==560
    assert not {extract(r['public'])[0] for r in train}&{extract(r['public'])[0] for r in dev}
    tok=Tokenizer.from_file(str(TOK))
    def ids(pub):
        return tok.encode(''.join('<|im_start|>'+r['role']+'\n'+r['content']+'<|im_end|>\n' for r in pub)+'<|im_start|>assistant\n',add_special_tokens=False).ids
    logs={}
    for d in TRAIN:
        f=d/'rollouts.jsonl'
        assert digest(f)==src['sources'][d.name]['rollouts']
        logs[d.name]={x['id']:x for x in rows(f)}
    selected=[];review=[];source=[]
    for k,r in enumerate(screened(V/'pack02','train')):
        x=train[r['i']-1]
        q,stem=question(x)
        assert r['q']==q and stem==r['stem'] and r['t']==x['texts'][0]
        p=ids(x['public'])
        seen={}
        for name,table in logs.items():
            b=table[x['id']]
            assert p==b['prompt'] and len(b['tokens'])<=192
            t=tok.decode(b['tokens'])
            seen.setdefault(t,[]).append(name)
        assert list(seen)==x['texts']
        pair=sorted(list(seen)[1:],key=lambda t:salt('draw',1216,q,x['id'],t))[:2]
        assert len(pair)==2
        for a,t in enumerate([r['t']]+pair):
            record=dict(split='train',i=k,q=q,arm=str(a),stem=stem,text=t,id=x['id'],public=x['public'][1]['content'])
            selected.append(record)
            source.append(dict(i=k,q=q,arm=str(a),runs=seen[t]))
            if a:review.append(record)
    review.sort(key=lambda r:salt('order',1216,r['id'],r['text']))
    assert len(review)==154
    write(out/'blind.jsonl',[dict(idx=j,q=r['q'],stem=r['stem'],text=r['text']) for j,r in enumerate(review)])
    write(out/'key.jsonl',[dict(idx=j,i=r['i'],arm=r['arm']) for j,r in enumerate(review)])
    write(out/'train.jsonl',selected);write(out/'origin.jsonl',source)
    gen={}
    for d in (D/'check_full03/generated',S/'check_full/generated'):
        for k,h in load(d/'done.json').items():
            f=d/(k+'.jsonl')
            assert digest(f)==h
            gen[k]=rows(f)
    public=[]
    for i,r in enumerate(dev,1):
        q,stem=question(r)
        if 'image_' in stem:continue
        prompt=ids(r['public'])
        for k,values in gen.items():
            x=values[i-1]
            assert x['id']==r['id'] and x['prompt']==prompt and tok.decode(x['tokens'])==x['content']
            public.append(dict(split='dev',i=i,q=q,arm=k,stem=stem,text=x['content'],id=r['id'],public=r['public'][1]['content']))
    assert len(public)==602
    write(out/'dev.jsonl',public)
    dump(out/'lock.json',{str(x):digest(x) for x in [Path(__file__),TOK,out.parent/'预案.md',PACK/'manifest.json',*out.iterdir()]})
    print(len(selected),len(public))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
