"""Exploratory checks. Keep the original 61 and 140 denominators in the main analyses."""
from .analysis import *
def report(o):
    b=o.parent
    for d in ['content_report01','evidence_dev01']:
        assert digest(b/d/'items.jsonl')==read(b/d/'summary.json')['sha']
    ev=rows(b/'evidence_dev01/items.jsonl')
    by={(x['i'],x['name']):x for x in ev}
    sc={(x['i'],x['name']):x['score']['avg'] for x in rows(b/'content_report01/items.jsonl')}
    ex={(x['i'],x['name']):x['explicit'] for x in rows(b/'evidence03/items.jsonl')}
    ids=sorted(set(t['i'] for t in ev))
    absent=set(t['i'] for t in ev if t['unclear'])
    assert len(ev)==len(ex)==len(by)==305 and len(ids)==61 and len(sc)==700
    assert all(t['unclear']==(t['reason']=='请求失败') for t in ev)
    o.mkdir()
    result={'absent':sorted(absent),'n_all':61-len(absent),'by_arm':{}}
    for k in ['parent','once','fixed','live','perm']:
        vals=Counter()
        for i in ids:
            x=by[i,k]
            if i not in absent:
                for m in ['ok','assume','history','math','use']:vals[m]+=int(x[m])
                vals['both']+=int(x['ok'] and ex[i,k])
            if not x['unclear'] and sc[i,k]>=4:
                vals['high']+=1
                vals['high_with_assumption']+=int(x['assume'])
                vals['high_with_any_error']+=int(not x['ok'])
                vals['high_with_math']+=int(x['math'])
        result['by_arm'][k]=dict(vals)
    write(o/'summary.json',result);print(result)
if __name__=='__main__':report(Path(sys.argv[1]))
