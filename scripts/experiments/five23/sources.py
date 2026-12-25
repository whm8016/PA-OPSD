from . import *
from ..dk_teacher128 import R as DK,card
from ..tutor_harness20.design import tokenizer,encode
from .run import panel
import sys,re
def check(tag):
    d=R/tag
    d.mkdir()
    data=panel()
    jobs=read(DK/'demo/jobs.json')
    reviews=rows(X/'plan01/jobs.jsonl')
    drafts=rows(DK/'draft01/result/draft.jsonl')
    assert len(data)==len(jobs)==len(reviews)==len(drafts)==128
    assert sha(X/'audit01/read.jsonl')==read(X/'audit01/verified.json')['read_sha']
    assert sha(X/'audit01/verified.json')==read(X/'pack01/verified.json')['audit']
    tk=tokenizer()
    arr=[]
    for x,p,h,z in zip(data,jobs,reviews,drafts,strict=True):
        assert p==x['public'] and encode(p)==z['prompt'] and h['id']==x['id']==z['id']
        txt=h['messages'][-1]['content']
        assert z['content']==tk.decode(z['tokens'])
        assert all(part['text'] in z['content'] and part['text'] in txt for part in h['parts'])
        assert all(a in txt for a in p[1]['content'].split('请直接写教学反馈。')[0].strip().splitlines() if a.strip())
        entry=dict(i=x['i'],same_public=True,draft=z['content'],active=x['active'],old_advice=h['active'],parts=len(h['parts']),correction=x.get('step'))
        arr.append(entry)
    lines(d/'audit.jsonl',arr)
    dump(d/'verified.json',dict(n=len(arr),advice=sum(bool(x['old_advice']) for x in arr),draft_ids=sum(bool(re.search(r'\[\d+\]',x['draft'])) for x in arr),audit=sha(d/'audit.jsonl'),api=0))
if __name__=='__main__':check(sys.argv[1])
