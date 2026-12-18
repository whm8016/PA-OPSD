"""Two-token diagnostic only. Cached generation remains the source of truth."""
from .paths import *
def adjust(raw,tok,seen,penalty):
    return raw if tok not in seen else raw*penalty if raw<0 else raw/penalty
def run(o):
    o.mkdir()
    b=o.parent
    stat=(b/'interim01.log').read_bytes()
    if stat.startswith(b'\xff\xfe'):stat=stat.decode('utf16')
    else:stat=stat.decode('utf-8-sig')
    assert '"repetition_penalty": 1.05' in stat
    orig=rows(b/'probe01/result/forks.jsonl')
    people={r['i']:r for r in rows(b/'probe01_in/train.jsonl')}
    pairs={r['i']:r for r in read(b/'probe01_in/pairs.json')}
    tok=Tokenizer.from_file(str(TOK))
    rec=[]
    for r,t in zip(orig,rows(b/'fork01/matched_parent.jsonl'),strict=True):
        i=r['i']
        assert i==t['i'] and r['model']==t['model']
        prefix=people[i]['prompt']+pairs[i]['prefix']
        w,l=r['win'],r['lose']
        assert {w,l}.isdisjoint({151645,151643})
        a,c=r['win_logit'],r['lose_logit']
        z=adjust(a,w,prefix,1.05)-adjust(c,l,prefix,1.05)
        obj=dict(**t,win=tok.decode([w]),lose=tok.decode([l]),win_prior=w in prefix,lose_prior=l in prefix,
            adjusted=z,pick='win' if z>0 else 'lose' if z<0 else 'tie')
        add(o/'check.jsonl',obj)
        rec.append(obj)
    valid=[r for r in rec if r['side'] in ('win','lose')]
    counts={}
    for f in ('preferred','pick'):
        counts[f]=Counter('tie' if r[f]=='tie' else 'match' if r['side']==r[f] else 'opposite' for r in valid)
    print(len(rec),len(valid),counts)
    for r in rec:
        if r['i'] in [110,149] and r['model'] in ('parent','phase01'):
            print(r['i'],r['model'],r['win'],r['lose'],r['delta'],r['adjusted'],r['side'])
    write(o/'summary.json',dict(entry=digest(__file__),counts=counts,n=len(rec),valid=len(valid),config=digest(b/'interim01.log')))
if __name__=='__main__':run(Path(sys.argv[1]))
