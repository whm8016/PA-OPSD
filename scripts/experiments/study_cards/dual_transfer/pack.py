"""Authenticate the original public prompts and decoded drafts without opening ratings."""
from ..dual_read.freeze import PRIOR,BASE as OLD,PACK,sha,read,load,write,save,verify,Path,extract,digest,eligible,sys
from ..lesson_rank.pack import ROOT,PARENT
from tokenizers import Tokenizer
BASE=ROOT/'dual_transfer_20261216_r1'
CP=ROOT/'citation_prefix_20261216_r2'
CS=ROOT/'citation_swap_20261216_r2'
OC=ROOT/'order_consistency_20261216_r1'
FOLDERS=(ROOT/'grounded_opd_bupt_20261215_r1/uniform',CP/'teacher',CP/'evidence',CS/'repeat',CS/'swap',OC/'sft314',OC/'consistent314')
NAMES=[p.name for p in FOLDERS]
def run(out):
    out.mkdir()
    pub=read(PACK/'public.jsonl')
    verify(OLD/'freeze01')
    old=read(OLD/'freeze01/choices.jsonl')
    manifest=load(PACK/'manifest.json')
    assert manifest['dev']==sha(PACK/'public.jsonl') and manifest['train']==sha(PACK/'train.jsonl')
    train=read(PACK/'train.jsonl')
    assert len(train)==420 and len(pub)==140
    assert not {r['id'].split('||')[0] for r in train}&{r['id'].split('||')[0] for r in pub}
    assert not {extract(r['public'])[0] for r in train}&{extract(r['public'])[0] for r in pub}
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    def ids(x):return tok.encode(''.join('<|im_start|>'+z['role']+'\n'+z['content']+'<|im_end|>\n' for z in x)+'<|im_start|>assistant\n',add_special_tokens=False).ids
    prompts=[ids(x['public']) for x in pub]
    records=[];models={}
    for path in FOLDERS:
        generate=path/'generate'
        cfg=load(generate/'config.json')
        info=load(path/'verified.json')
        setup=load(path/'config.json')
        assert set(setup['ids'])=={r['id'] for r in train}
        assert info['updates']==105 and setup['parent']==PARENT
        assert cfg['adapter_sha256']==info['adapter']==sha(path/'adapter/adapter_model.safetensors')
        assert cfg['base_revision']=='a09a35458c702b33eeacc393d103063234e8bc28'
        assert cfg['greedy'] and cfg['batch_size']==4 and cfg['max_new_tokens']==192
        f=generate/'responses.jsonl'
        assert sha(f)==info['sha256']
        rows=read(f)
        for j,(r,x) in enumerate(zip(rows,pub,strict=True)):
            assert r['prompt']==prompts[j] and r['id']==x['id']
            assert len(r['tokens'])<=192 and r['content'].strip() and tok.decode(r['tokens'],skip_special_tokens=True)==r['content']
            if records:assert r['prediction']==records[0][j]['prediction']
            else:assert r['content']==x['texts'][0]
        records.append(rows)
        models[path.name]=dict(seed=setup['seed'],cfg=cfg,text=sha(f),setup=sha(path/'config.json'),receipt=sha(path/'verified.json'))
    answer=[];drafts=[]
    for j,(x,prev) in enumerate(zip(pub,old,strict=True)):
        texts=[r[j]['content'] for r in records]
        q=extract(x['public'])[0]
        question=x['public'][1]['content'].split('\n知识点:')[0].split('\n',2)[2]
        keep,flags,blind=eligible(x['public'],texts)
        assert prev['id']==x['id'] and prev['qid']==q and prev['flags'][0]==flags[0] and blind==prev['image']
        hashes=list(map(digest,texts))
        answer.append(dict(j=j,id=x['id'],qid=q,blind=blind,question=question,texts=texts,hashes=hashes,flags=flags,
                     predicted=records[0][j]['prediction'],prompt=prompts[j],old=prev['h'][:6]))
        if not blind:
            for i,text in enumerate(texts):
                if i and hashes.index(hashes[i])!=i:continue
                if i==0 and j!=1:continue
                drafts.append(dict(j=j,i=i,question=question,text=text,digest=hashes[i]))
    assert len(drafts)>450 and drafts[0]['i']==0
    write(out/'all.jsonl',answer)
    write(out/'drafts.jsonl',drafts)
    save(out/'done.json',dict(models=models,code=sha(Path(__file__)),plan=sha(BASE/'预案.md'),api=0,n=len(drafts),
                            hashes={p.name:sha(p) for p in out.iterdir()}))
    print(len(drafts),sum(not x['blind'] for x in answer),len({r['qid'] for r in answer}))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
