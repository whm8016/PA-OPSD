"""Locate the exact public 199+1 interaction windows within the released XES3G5M rows.

Does not inspect other users or use events outside those windows for model inputs.
"""
from datetime import timezone
from collections import Counter
from pathlib import Path
import csv,sys
from . import R,SRC,J,inputs,rows,read,dump,lines,sha,card,qid
from ..dk_teacher128.evidence import raw
from ..study_cards.classifier_content import XES,unpack,fields

FILE=XES/'test_quelevel.csv'
META=XES.parent/'metadata/questions.json'
FIELDS=['fold','uid','questions','concepts','responses','timestamps']

def event(s):
    x=fields(s)
    assert x['result'] in ('正确','错误')
    return x['qid'],int(x['result']=='正确'),round(x['date'].replace(tzinfo=timezone.utc).timestamp()*1000)

def by_user(allowed):
    seen=set();user={}
    with FILE.open(encoding='utf8',newline='') as fp:
        assert next(fp).strip().split(',')==FIELDS
        for line in fp:
            uid=line.split(',',2)[1]
            if uid not in allowed:continue
            assert uid not in seen
            src=dict(zip(FIELDS,next(csv.reader([line])),strict=True))
            assert uid==src['uid']
            user[uid]=list(zip(src['questions'].split(','),map(int,src['responses'].split(',')),
                             map(int,src['timestamps'].split(',')),strict=True))
            seen.add(uid)
    assert seen==allowed
    return user

def match(seq,window):
    assert len(window)==200
    pos=[j for j,z in enumerate(seq) if z==window[-1] and j>=199 and seq[j-199:j+1]==window]
    assert len(pos)==1,('exact windows',len(pos))
    return pos[0]

def one(z,src,i,user,meta):
    cur,old=unpack(src)
    assert src['sample_id']==z['id'] and len(old)==199
    window=list(map(event,old+[cur]))
    now=window[-1]
    assert now[1]==0 and now[0]==qid(z)
    uid=z['id'].split('|')[0]
    seq=user[uid];end=match(seq,window)
    start=end-199
    prev=window[:199]
    assert all(t<=now[2] for q,y,t in prev)
    for q,y,t in window:assert set(meta[q])=={'content','kc_routes','answer','analysis','type','options'}
    copied=[event(v) for v in card(z)['可引用历史']]
    assert all(x in prev and x[2]<now[2] for x in copied)
    return dict(i=i,q=now[0],first_row_index=start,last_row_index=end,events=200,
        same_time=sum(t==now[2] for _,_,t in prev),timestamps=len(set(t for _,_,t in prev)),
        earlier_outside=sum(t<now[2] for q,y,t in seq[:start]),
        different_times=sum(t1!=t2 for (_,_,t1),(_,_,t2) in zip(window,window[1:])),
        displayed=len(copied),right=sum(y for _,y,_ in prev),wrong=sum(1-y for _,y,_ in prev),
        nonbinary=sum(y not in (0,1) for q,y,t in window))

def main(folder):
    assert folder.isalnum()
    dest=R/folder;dest.mkdir()
    fit,_,dev=inputs()
    ids={x['id'].split('|')[0] for x in fit+dev}
    assert len(ids)==268
    user=by_user(ids)
    meta=read(META)
    result={}
    summary=read(J/'state01/summary.json')
    for name,data,f in [('train',fit,'sft_legacy.jsonl'),('dev',dev,'dev_prompts.jsonl')]:
        p=raw/f
        assert sha(p)==summary['source'][name]
        db={x['sample_id']:x for x in rows(p)}
        items=[]
        for i,x in enumerate(data,1):
            try:z=one(x,db[x['id']],i,user,meta)
            except Exception:
                print(name,i,qid(x))
                raise
            items.append(z)
        path=dest/(name+'.jsonl')
        lines(path,items)
        totals={k:sum(x[k] for x in items) for k in ('events','right','wrong','same_time','earlier_outside','displayed','nonbinary')}
        assert totals['same_time']==summary[name]['tied'] and totals['right']+totals['wrong']==199*len(data)
        result[name]=dict(**totals,n=len(data),present=len(items),sha=sha(path),source=sha(p),
            with_earlier=sum(x['earlier_outside']>0 for x in items),
            with_tie=sum(x['same_time']>0 for x in items),
            outsiders_min=min(x['earlier_outside'] for x in items),outsiders_max=max(x['earlier_outside'] for x in items))
        print(name,result[name])
    out=dict(files={f.name:sha(f) for f in (FILE,META)},uid_match=len(user),header=FIELDS,
             metadata_fields=sorted(meta['2287']),roles=result,script=sha(SRC/'origin.py'),
             matched_on=['uid','ordered_questions','responses','millisecond_timestamps'],
             source_table=FILE.as_posix(),meta=META.as_posix(),other_inputs=False,updates=0,api=0)
    dump(dest/'verified.json',out)
if __name__=='__main__':main(sys.argv[1])
