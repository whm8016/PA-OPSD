"""Record effect of tie resolution on source selection, content and metrics."""
import json,sys
from pathlib import Path
from .fit import dump,rows,load,digest

def run(out):
    out.mkdir();root=out.parent
    info={}
    for name in ('seven','six'):
        a,b=[rows(root/f'fit0{i}/{name}.jsonl') for i in [1,2]]
        diffs=[];total=0
        for x,y in zip(a,b,strict=True):
            assert x['id']==y['id'] and x['hash']==y['hash'] and x['choice'].keys()==y['choice'].keys()
            for k,j in x['choice'].items():
                t=y['choice'][k];total+=1
                assert x['hash'][j]==y['hash'][t]
                if j!=t:diffs.append(dict(i=y['i'],method=k,old=j,new=t,hash=x['hash'][j]))
        info[name]=dict(total=total,source_changes=len(diffs),text_changes=0,changes=diffs)
    a,b=[load(root/f'score0{i}/metrics.json') for i in [1,2]]
    info['same']={k:a[k]==b[k] for k in a if k!='sources'}
    print([(name,info[name]['total'],info[name]['source_changes']) for name in ['seven','six']],info['same'])
    dump(out/'result.json',info)
if __name__=='__main__':run(Path(sys.argv[1]))
