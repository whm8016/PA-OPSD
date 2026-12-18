"""Replay the exact greedy prefix with KV cache. Examine both logits and processed scores."""
from ..tutor_balance.engine import Engine
from ..tutor_repair.task import Path,read,rows,add,write,digest
import sys
def run(o):
    import torch
    from transformers import RepetitionPenaltyLogitsProcessor
    b=o.parent
    assert digest(b/'gpu01/drafts.jsonl')==read(b/'gpu01/done.json')['sha']
    ys=rows(b/'gpu01/drafts.jsonl')
    heads=rows(b/'matrix01/matrix.jsonl')
    assert len(ys)==24 and len(heads)==96
    o.mkdir()
    net=Engine(o,[]);net.net.eval()
    assert net.net.generation_config.repetition_penalty==1.05
    processor=RepetitionPenaltyLogitsProcessor(1.05)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for j in range(0,len(ys),2):
            pair=ys[j:j+2]
            width=max(len(y['prompt']) for y in pair)
            x=torch.full((2,width),net.tok.eos_token_id,device='cuda',dtype=torch.long)
            mask=torch.zeros_like(x)
            n=len(heads[4*j]['tokens'])
            for r,y in enumerate(pair):
                size=len(y['prompt']);x[r,-size:]=x.new_tensor(y['prompt']);mask[r,-size:]=1
                assert heads[4*(j+r)]['tokens']==y['tokens'][:n]
            z=net.net.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=n+2,use_cache=True,
                pad_token_id=net.tok.eos_token_id,return_dict_in_generate=True,output_scores=True,output_logits=True)
            for r,y in enumerate(pair):
                same=z.sequences[r,width:].tolist()==y['tokens'][:n+2]
                assert same
                for k in [n,n+1]:
                    raw=z.logits[k].float()
                    expected=processor(z.sequences[:,:width+k],raw.clone())
                    scores=z.scores[k].float()
                    assert torch.equal(scores,expected)
                    a=int(raw[r].argmax());c=int(scores[r].argmax())
                    assert c==y['tokens'][k]
                    add(o/'read.jsonl',dict(i=y['i'],j=j+r,position=k-n,exact=same,raw=net.tok.decode([a]),actual=net.tok.decode([c]),
                        raw_ids=[a,c],before=[float(raw[r,l]) for l in (a,c)],after=[float(scores[r,l]) for l in (a,c)]))
            del z
            print(j+2,flush=True)
        assert net.frozen() and torch.equal(net.start,net.flat())
    write(o/'done.json',dict(steps=0,n=len(ys),sha=digest(o/'read.jsonl')))
if __name__=='__main__':run(Path(sys.argv[1]))
