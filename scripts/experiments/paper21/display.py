"""Offline record preview. Never translate an untrusted claim into a verified one."""
from datetime import datetime
from collections import Counter
import re,sys
from . import R,P,rows,read,dump,sha,lines,hidden
from .refs import expand
from ..dk_teacher128 import header,card,qid

def timestamp(record):
    return datetime.fromisoformat(record.rsplit('\n时间: ',1)[1].splitlines()[0])

def preview(person,index):
    # person is supplied by the session, never chosen by the language model.
    if type(index)!=str or not re.fullmatch('[0-9]{1,8}',index) or index==qid(person):
        return 'invalid',None
    history=card(person)['可引用历史']
    seen=[row for row in history if row.startswith('['+index+']\n')]
    if not seen:return 'outside',None
    if len(seen)!=1:return 'ambiguous',None
    record=seen[0]
    try:
        if not timestamp(record)<timestamp(header(person)):return 'time',None
        text,_,tail=record.split('\n',1)[1].partition('\n知识点:')
        result=tail.rsplit('\n结果: ',1)[1].strip()
    except (TypeError,IndexError,ValueError):
        return 'structure',None
    if not text.strip() or result not in ('正确','错误'):return 'structure',None
    if 'image_' in text:return 'image',None
    # Plain text for a separate history pane. No generated explanations or identifiers.
    return 'ok',dict(title='你之前做过这道题',question=text,outcome='当时答对了' if result=='正确' else '当时没答对')

def audit(folder):
    d=R/'math00';src=d/'b1.jsonl'
    assert sha(src)==read(d/'verified.json')['files'][src.name]
    dev=rows(P/'dev.jsonl')
    docs=[]
    for x,z in zip(dev,expand(dev,rows(src)),strict=True):
        ids=list(dict.fromkeys(z['brackets']+z['words']))
        status,view=preview(x,ids[0]) if len(ids)==1 else ('multiple' if ids else 'none',None)
        assert not z['external'] or view is None
        docs.append(dict(i=z['index'],requested=ids,status=status,display=view))
    assert len(docs)==140
    folder.mkdir()
    lines(folder/'preview.jsonl',docs)
    counts=dict(Counter(x['status'] for x in docs))
    dump(folder/'verified.json',dict(n=len(docs),counts=counts,api=0,source=sha(src),input=sha(P/'dev.jsonl'),output=sha(folder/'preview.jsonl')))
    print(counts)
if __name__=='__main__':
    hidden();audit(R/sys.argv[1])
