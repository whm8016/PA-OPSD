from .pack import *
import random,math
from ..lesson_rank.pack import OLD
def run(out):
    out.mkdir()
    src=BASE/'pack01';prm=BASE/'math01'
    assert verify(src)['plan']==sha(BASE/'预案.md') and verify(prm)['n']==185
    assert load(prm/'config.json')['data']==sha(src/'done.json')
    scores=read(prm/'rows.jsonl')
    assert scores[0]['j']==-1
    pairs=read(src/'pairs.jsonl')
    for i,x in enumerate(pairs):
        for side,v in enumerate(x['options']):
            s=scores[1+2*i+side]
            assert (s['j'],s['i'],s['digest'])==(x['j'],side,digest(v['text']))
            assert s['logits'][-1]==s['value'] and math.isfinite(s['value'])
            v['math']=s['value']
    train=[x for x in pairs if not x['held']]
    random.Random(1216).shuffle(train)
    held=[x for x in pairs if x['held']]
    assert not {x['question'] for x in train}&{x['question'] for x in held}
    assert not {x['q'] for x in train}&{x['q'] for x in held}
    dev=[]; f=OLD/'uniform/generate/responses.jsonl'
    assert sha(f)==load(PREV/'pack01/done.json')['models']['uniform']['text']
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    for j,(x,z) in enumerate(zip(read(PACK/'public.jsonl'),read(f),strict=True)):
        p=prompt(tok,x['public'])
        assert x['id']==z['id'] and z['prompt']==p and z['content']==x['texts'][0]
        assert z['prediction']==x['public'][1]['content'].split('\n预测诊断：')[1].splitlines()[0]
        dev.append(dict(j=j,id=x['id'],public=x['public'],prompt=p,prediction=z['prediction'],q=extract(x['public'])[0]))
    assert len(train)==65 and len(held)==27 and len(dev)==140
    assert len({x['id'] for x in train+held+dev})==232
    for name,items in [('train',train),('held',held),('dev',dev)]:write(out/(name+'.jsonl'),items)
    print('pairs',len(train),len(held),'dev',len(dev))
    for group in (train,held):
        print('left/tie/right',Counter((x['options'][0]['math']>x['options'][1]['math'])-(x['options'][0]['math']<x['options'][1]['math']) for x in group))
    save(out/'manifest.json',dict(lr=1e-5,files={p.name:sha(p) for p in out.iterdir()},pack=sha(src/'done.json'),
        math=sha(prm/'done.json'),dev=sha(f),plan=sha(BASE/'预案.md'),entry=sha(Path(__file__)),seed=1216))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
