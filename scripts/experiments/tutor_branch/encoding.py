"""Audit byte-split Han characters and non-canonical segmentations. Never modify training tokens."""
import statistics
from .paths import *
def run(o):
    o.mkdir()
    b=o.parent
    tok=Tokenizer.from_file(str(TOK))
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    rec=[]
    lessons=sum(read(b/'probe01_in/lessons.json'),[])
    for x,d,z in zip(lessons,rows(b/'audit_probe02/diff.jsonl'),rows(b/'reach02/trace.jsonl'),strict=True):
        y=x['step'];t=x['hint'];p=x['prefix']
        assert tok.decode(p+y)==x['sentence']+t
        n=next(j for j in range(1,len(y)+1) if '\ufffd' not in tok.decode(y[:j]))
        canonical=enc(x['sentence']+t)
        assert tok.decode(canonical)==x['sentence']+t
        v=dict(i=x['i'],stage=z['round'],status=z['status'],first_text=tok.decode(y[:n]),first_ids=y[:n],
            space=t.startswith(' '),units=n,canonical=canonical==p+y,first_diff=common(y,enc(t)),
            n=len(y),before=d['rank_before'],after=d['rank_after'],top=d['top'],loss=z['first'])
        assert x['i']==d['i']==z['i']
        add(o/'tokens.jsonl',v);rec.append(v)
    report={}
    for lab,rs in [('space',[r for r in rec if r['space']]),('plain',[r for r in rec if not r['space']]),
      ('plain_canonical',[r for r in rec if not r['space'] and r['canonical']])]:
        report[lab]=dict(count=len(rs),split=sum(r['units']>1 for r in rs),outcomes=Counter(r['status'] for r in rs),
            rank_before=statistics.median(v['before'] for v in rs),rank_after=statistics.median(v['after'] for v in rs),
            range_after=[min(r['after'] for r in rs),max(r['after'] for r in rs)],top=sum(r['top'] for r in rs))
        print(lab,report[lab])
    write(o/'summary.json',dict(tokenizer=digest(TOK),entry=digest(__file__),groups=report))
if __name__=='__main__':run(Path(sys.argv[1]))
