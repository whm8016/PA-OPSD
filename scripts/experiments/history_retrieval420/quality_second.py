"""Codex reading notes. Not an independent blinded human rating."""
from .quality_select import Q,B
from .live_gpu import read,rows,dump,sha
from .cardpool import lines
from .live import fields
import re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
def run(out):
    path=Q/'codex_review.txt'
    notes=path.read_text(encoding='utf8').strip().splitlines()
    assert len(notes)==140
    frozen=Q/'select01/dev.jsonl'
    assert sha(frozen)==read(Q/'select01/status.json')['dev']
    gold=rows(B/'harness_review_20261222_r1/measure01/dev.jsonl')
    data=[];counts=defaultdict(Counter);compare=Counter()
    clusters=defaultdict(list)
    for i,(line,x,y) in enumerate(zip(notes,rows(frozen),gold,strict=True),1):
        assert x['id']==y['key']
        scores={k:int(v) if v!='-' else -1 for k,v in re.findall(r'([A-F])([0-3-])',line)}
        choices={};used=set()
        for arm in ['rule','learn']:
            pos=x['positions'][arm][0]
            k=x['labels'][str(pos)]
            used.add(k)
            old=x['docs'][str(pos)]
            q=fields(old)['qid'];score=scores[k];matches=q in y['refs']
            result=fields(old)['result']
            choices[arm]=dict(pos=pos,q=q,score=score,match=matches,old=old)
            c=counts[arm]
            c.update(n=1,useful=score>=2,direct=score==3,unknown=score<0,weak=score==1,irrelevant=score==0,
                hits=matches,other=bool(y['refs']) and not matches,other_good=bool(y['refs']) and not matches and score>=2,
                right=result=='正确',wrong_usable=score>=2 and result=='错误',unlabelled=not y['refs'],unlabelled_good=not y['refs'] and score>=2)
        assert used==set(scores)
        a,b=choices.values();u,v=a['score'],b['score']
        outcome='同一事件' if a['pos']==b['pos'] else '待定' if min(u,v)<0 else '同分' if u==v else '学习型' if v>u else '纯规则'
        compare[outcome]+=1
        clusters[fields(x['now'])['qid']].append(int(v>=2)-int(u>=2))
        data.append(dict(i=i,id=x['id'],current=x['now'],refs=y['refs'],pair=choices,win=outcome,note=re.sub('^(?:[A-F][0-3-] )+','',line)))
    vals=np.array([[sum(v),len(v)] for v in clusters.values()])
    rng=np.random.default_rng(42)
    samples=vals[rng.integers(len(vals),size=(10000,len(vals)))].sum(axis=1)
    result=dict(counts=counts,compare=compare,ci=np.quantile(samples[:,0]/samples[:,1],[.025,.975]).tolist())
    dump(out/'config.json',dict(code=sha(Path(__file__)),notes=sha(path),frozen=sha(frozen),api=0,reviewer='Codex',independent=False))
    lines(out/'notes.jsonl',data)
    dump(out/'summary.json',result)
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]))
