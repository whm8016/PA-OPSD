"""Fail on non-reproducible decisions, metrics or labels."""
import sys
from pathlib import Path
from .fit import ROOT,load,dump,digest

def run(out):
    out.mkdir();root=out.parent;ref=ROOT/'tutor_switch_20261216_r1'
    assert root.resolve()!=ref.resolve()
    proof={}
    for key in ['input01/train.jsonl','input01/dev.jsonl','input01/blind.jsonl','fit02/models.npz','fit02/seven.jsonl','fit02/six.jsonl',
                'audit02/cases.jsonl','cv01/predictions.jsonl','match01/seven.npy','match01/six.npy','retain02/seven.jsonl','retain02/six.jsonl',
                'budget01/seven.jsonl','budget01/six.jsonl','view02/换稿复核.html']:
        proof[key]=digest(root/key)
        assert proof[key]==digest(ref/key),key
    for key in ['score02/metrics.json','cv01/done.json','match01/done.json','retain02/done.json','budget01/done.json']:
        a,b=load(root/key),load(ref/key)
        a.pop('sources',None);b.pop('sources',None)
        assert a==b,key
        proof[key]=True
    dump(out/'verified.json',proof)
    print(len(proof),'checks passed')
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
