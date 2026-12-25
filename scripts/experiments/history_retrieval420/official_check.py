"""No fitting. Token bounds, target identity and retrospective claim review."""
from pathlib import Path
import sys,statistics
from transformers import AutoTokenizer
from .live_gpu import rows,read,sha,dump,ROOT
from .live import cc,ids
from .cardpool import lines
from .official_implicit import inspect

def check(out):
    b=out.parent
    tokenizer=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    src=b/'audit01/sft420_evidence_checked.jsonl'
    targets={x['id']:x['content'] for x in rows(ROOT/'pack02/retain/sft420.jsonl')}
    dump(out/'config.json',dict(api=0,script=sha(Path(__file__)),source=sha(src),legacy=sha(ROOT/'pack02/retain/sft420.jsonl')))
    result={}
    for k,src in [('train',src),('dev',b/'release02/dev_sft420.jsonl'),('compact',b/'release02/dev_compact.jsonl')]:
        lengths=[]
        for x in rows(src):
            p=tokenizer.apply_chat_template(x['public'],tokenize=False,add_generation_prompt=True)
            prefix=tokenizer.encode(p,add_special_tokens=False)
            n=192
            if k=='train':
                assert x['content']==targets[x['id']]
                y=tokenizer.encode(x['content'],add_special_tokens=False)+[tokenizer.eos_token_id]
                assert tokenizer.encode(p+x['content']+tokenizer.eos_token,add_special_tokens=False)==prefix+y
                n=len(y)
            assert len(prefix)+n<=32768
            lengths.append(dict(id=x['id'],prompt=len(prefix),budget=n))
        assert len(lengths)==(420 if k=='train' else 140)
        lines(out/f'{k}.jsonl',lengths)
        result[k]=dict(n=len(lengths),median=statistics.median(t['prompt'] for t in lengths),
                       max_total=max(t['prompt']+t['budget'] for t in lengths),total_budget=sum(t['budget'] for t in lengths))
    assert result['train']['total_budget']==69574
    public={x['sample_id']:cc.unpack(x) for x in rows(ROOT/'pool01/dev.jsonl')}
    for arm in ['old','retain']:
        checks=[]
        for x in rows(ROOT/f'report02/{arm}/{arm}.jsonl'):
            cur,h=public[x['id']]
            shown=[h.index(t)+1 for t in x['record']]
            info=inspect(x['text'],cur,h,shown)
            checks.append(dict(id=x['id'],text=x['text'],shown=shown,checks=info))
        assert len(checks)==140
        lines(out/(arm+'.jsonl'),checks)
        result[arm]=dict(n=140,linked=sum(bool(x['checks'].get('links')) for x in checks),
            outside_candidates=sum(bool(x['checks'].get('outside')) for x in checks))
    print(result)
    dump(out/'summary.json',result)
if __name__=='__main__':check(Path(sys.argv[1]))
