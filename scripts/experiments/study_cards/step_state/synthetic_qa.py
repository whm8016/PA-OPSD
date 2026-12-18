"""Offline end-to-end contract test with entirely artificial scores. Never mix with empirical outputs."""
from collections import Counter
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from scipy.special import log_softmax
from .io import use,write,read,rows,sha,lines
from . import assess,paired_read,twin,flips,read_tree
def run(out,test,paired,facts,single,joint,storage):
    first='MOCKED_predictions'
    last='MOCKED_interventions'
    names='ce off live pure continuation replay reset blank guard note slotblank slotnote hard'.split()
    display=['base']+[n+'_'+str(seed) for n in names for seed in (42,314,2026)]
    f=[z for z in display if z.split('_')[0] in 'ce live off note continuation blank guard slotblank slotnote hard'.split()]
    def mock(panel,folders):
        x=rows(use(panel,'samples.jsonl'))
        records={}
        rng=np.random.default_rng(143)
        for e in x:
            logits=rng.normal(size=(13,3))
            y=read_tree.greedy(logits)
            z=read_tree.code(y);tokens=[15+int(a) for a in z]
            t=np.column_stack((logits[read_tree.prefix(y)],np.ones(3),tokens)).tolist()
            item=dict(greedy=z,direct=dict(trace=t,tokens=tokens,action=z))
            if panel==test:item.update(log=log_softmax(logits,1),tree_code=z)
            records[e['i'],e['order'],e['arm']]=item
        return {k:records for k in (f if panel==facts else display)},dict.fromkeys(f if panel==facts else display,'SYNTHETIC')
    def use2(folder,name):
        if folder in (first,last):return out/folder/name
        return use(folder,name)
    for label in (first,last,'MOCKED_pairs','MOCKED_twins'):(out/label).mkdir()
    with ExitStack() as stack:
        for mod in (assess,paired_read,flips,twin):
            stack.enter_context(patch.object(mod,'use',use2))
            if hasattr(mod,'read_models'):stack.enter_context(patch.object(mod,'read_models',mock))
        print('UNIT TEST ONLY. NO LIVE MODEL RESULTS.')
        assess.run(out/first,test,single,'NO_GPU')
        paired_read.run(out/'MOCKED_pairs',paired,single,first,'NO_GPU')
        flips.run(out/last,facts,single,'NO_GPU')
        twin.run(out/'MOCKED_twins',joint,last,first,storage,single)
    lines(out/'samples.jsonl',[{'stage':s,'sha':sha(use(s,'samples.jsonl'))} for s in [test,paired,facts,joint,storage]])
    write(out/'contract.json',dict(artificial=True,api=0,gpu=0,modules=['assess','paired_read','flips','twin'],
         hashes={p.relative_to(out).as_posix():sha(p) for p in out.glob('MOCKED*/*.json*')}))
