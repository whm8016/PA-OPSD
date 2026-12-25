"""Gold alignment only. No use in fitting, calibration, or input construction."""
from pathlib import Path
from .official_implicit import anchor,mask,explicit,inspect
from .live_gpu import ROOT,dump,rows,sha,read
from .live import cc,fields
from .cardpool import lines
from collections import Counter
import sys
def run(out):
    source=ROOT/'pool01/public.jsonl'
    public={r['sample_id']:cc.unpack(r) for r in rows(source)}
    dump(out/'config.json',dict(source=sha(source),code=sha(Path(__file__)),matcher=sha(Path(__file__).with_name('official_implicit.py')),api=0))
    result={}
    for part in ['train','dev']:
        data=[]
        for x in rows(ROOT/f'score01/{part}420.jsonl'):
            cur,h=public[x['id']]
            ids=explicit(x['raw'])-{fields(cur)['qid']}
            known={fields(t)['qid'] for t in h}
            visible=ids&known
            info=anchor(mask(x['raw']),cur,h)
            links={t['q'] for t in info['links']}
            data.append(dict(i=x['i'],id=x['id'],text=x['raw'],gold=sorted(visible),unknown=sorted(ids-known),
                             match=sorted(links),**info))
        lines(out/(part+'.jsonl'),data)
        labelled=[x for x in data if x['gold']]
        imp=[x for x in data if not x['gold']]
        result[part]=dict(n=len(data),explicit_people=len(labelled),explicit=sum(len(x['gold']) for x in labelled),
            unknown=sum(bool(t['unknown']) for t in data),implicit=Counter(x['status'] for x in imp),
            mask_found=sum(len(x['match']) for x in labelled),mask_hits=sum(len(set(x['match'])&set(x['gold'])) for x in labelled))
    print(result);dump(out/'status.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
