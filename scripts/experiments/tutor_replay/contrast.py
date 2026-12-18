"""Paired comparisons against training to copy or to retain the mistake."""
from pathlib import Path
import sys,numpy as np
from ..tutor_handoff.pack import dump,rows,load,digest,write
def run(root,out):
    out.mkdir()
    for src in ['sham01','fit01']:
        assert all(digest(root/src/k)==v for k,v in load(root/src/'done.json')['files'].items())
    d=rows(root/'input01/dev.jsonl')
    q,idx=np.unique([r['q'] for r in d],return_inverse=True)
    draws=np.random.default_rng(1216).integers(len(q),size=(10000,len(q)))
    denominator=np.bincount(idx)[draws].sum(1)
    def stat(m):
        x=m.mean(0)
        z=np.bincount(idx,weights=x)[draws].sum(1)/denominator
        return dict(mean=float(x.mean()),ci=np.quantile(z,[.025,.975]).tolist(),sums=m.sum(1).tolist())
    results={};m={};cases=[]
    for tag,src,name in [('base','fit01','ce')]+[(k,'fit01',k) for k in ['ce','wording','live','fixed','both','original']]+[('sham_'+k,'sham01/wrong',k) for k in ['ce','live','wording']]+[('copy','sham01/copy','ce')]:
        r=[load(root/src/f'{s}_{name}.json') for s in [1216,42,314,2718,2026]]
        a,b,c=np.array([(t['dev0'] if tag=='base' else t['epochs'][-1]['dev'])['mean'] for t in r]).transpose(2,0,1)
        assert not ((a==b)|(b==c)|(a==c)).any()
        vals=m[tag]=dict(vs_orig=1.*(b>a),vs_word=1.*(b>c),word_orig=1.*(c>a),both=1.*(b>np.maximum(a,c)),gap=b-c,gap_orig=b-a,word_gap=c-a)
        results[tag]={k:stat(v) for k,v in vals.items()}
        for i,x in enumerate(d):
            cases.append(dict(i=x['j'],q=x['q'],arm=tag,**{k:v[:,i].tolist() for k,v in vals.items()}))
        print(tag,*[results[tag][k]['sums'] for k in ['vs_orig','vs_word','word_orig']])
    paired={}
    for arm in ['ce','wording','live']:
        for ctrl in ['base','sham_'+arm,'copy','fixed']:
            paired[arm+'-'+ctrl]={k:stat(v-m[ctrl][k]) for k,v in m[arm].items()}
    dump(out/'results.json',dict(entry=digest(Path(__file__)),methods=results,paired=paired))
    write(out/'per_case.jsonl',cases)
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2])
