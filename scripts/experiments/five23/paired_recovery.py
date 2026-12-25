"""C and E paired checks on the same public development inputs. No scoring API."""
from . import *
from ..dk_teacher128 import qid,header
from ..dk_teacher128.compare import pair
import sys,re
import numpy as np

def compare(tag):
    dev=rows(A/'first_fit01/payload/dev.jsonl')
    d=R/tag
    d.mkdir()
    labels=[]
    raw=[]
    for key,letter in [('blend','C'),('local','E')]:
        f=R/(key+'_fit01')
        review=R/('review'+letter+'01')
        lock=read(R/('check'+letter+'01/lock.json'))
        assert lock['input']==sha(review/'marks.txt')
        assert read(f/'verified.json')['text_sha']==sha(f/'result/responses.jsonl')
        data=rows(f/'result/responses.jsonl')
        raw.append(data)
        marks={}
        for line,z in zip((review/'marks.txt').read_text('utf8').splitlines(),rows(review/'blind.jsonl'),strict=True):
            i,code,_=line.split(maxsplit=2)
            assert int(i)==z['i'] and [data[int(i)-1]['content']]==z['reply']
            marks[int(i)]=code
        labels.append(marks)
    paired=[]
    for i,(x,c,e) in enumerate(zip(dev,*raw,strict=True),1):
        assert x['id']==c['id']==e['id'] and c['prompt']==e['prompt'] and c['prediction']==e['prediction']
        valid='image_' not in header(x)
        assert all((i in m)==valid for m in labels)
        tagid=header(x).splitlines()[1].strip('[]')
        ref=[bool(set(re.findall(r'\[([0-9]+)\]',v['content']))-{tagid}) for v in (c,e)]
        marks=[m.get(i,'X') for m in labels]
        same=c['tokens']==e['tokens']
        if same:assert marks[0]==marks[1]
        paired.append(dict(i=i,q=qid(x),valid=valid,same=same,ref=ref,marks=marks,
                           error=[v in 'RCAO' for v in marks],progress=[v=='P' for v in marks]))
    lines(d/'pairs.jsonl',paired)
    summary={}
    for key in ['error','progress','ref']:
        sub=[x for x in paired if key=='ref' or x['valid']]
        ids=[x['q'] for x in sub]
        c,e=np.array([x[key] for x in sub],float).T
        summary[key]=dict(pair(e,c,ids),questions=len(set(ids)),C=int(c.sum()),E=int(e.sum()))
    assert len(paired)==140 and summary['error']['n']==86
    dump(d/'verified.json',dict(seed=42,resamples=20000,api=0,sha=sha(d/'pairs.jsonl'),**summary))
    print(summary)

if __name__=='__main__':compare(sys.argv[1])
