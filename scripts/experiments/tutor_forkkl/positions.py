"""Report the actual sampled token at peak transfer. Category is about its prefix, not the direction of the gradient."""
from .plan import *
import unicodedata
def classify(token,text):
    if token==151645:return 'stop'
    if not text.strip():return 'space'
    if '\ufffd' in text:return 'byte'
    if all(unicodedata.category(c).startswith('P') for c in text.strip()):return 'punctuation'
    return 'other'
def run(o):
    path=o.parent/'fit03/result/trace.jsonl'
    assert digest(path)==read(path.with_name('done.json'))['sha']['trace.jsonl']
    o.mkdir();tok=Tokenizer.from_file(str(TOK));out={}
    for arm in ['fixed','live']:
        samples=[x for x in rows(path) if x['tag']==arm]
        peaks=0;total=0.;marked=0.
        for x in samples:
            pos=x['mass'].index(max(x['mass']))
            chars=[tok.decode([t],skip_special_tokens=False) for t in x['roll']]
            tags=[classify(t,y) for t,y in zip(x['roll'],chars,strict=True)]
            mask=[tag in ['stop','punctuation','space'] for tag in tags]
            peaks+=mask[pos];total+=sum(x['mass']);marked+=sum(v for v,m in zip(x['mass'],mask,strict=True) if m)
            add(o/'peaks.jsonl',dict(i=x['i'],group=arm,j=pos,token=x['roll'][pos],word=chars[pos],kind=tags[pos],peak=x['mass'][pos],length=len(mask)))
        out[arm]=dict(n=len(samples),peak_structural=peaks,structural_share=marked/total)
    print(out);write(o/'summary.json',out)
if __name__=='__main__':run(Path(sys.argv[1]))
