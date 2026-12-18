"""Render raw, unedited turns and paired official receipts. Works offline."""
import json
from .pack import *
from ..harness.cross_scores import vector
from ...tutor_repair.task import split,H
def build(out,scores):
    out.mkdir()
    cfg=load(scores/'summary.json')
    assert load(scores/'recheck.json')['attempts']==cfg['attempts']==273
    pub=read(BASE/'panel01/dev.jsonl')
    full=read(BASE/'mechanism01/free.jsonl')
    timed=read(BASE/'clockfit01/checked.jsonl')
    raw=read(scores/'paired.jsonl');allrows=[]
    for x,t,u,v in zip(pub,full,timed,raw,strict=True):
        assert x['id']==t['id']==u['id']==v['id'] and v['i']==x['j']+1
        question,card,_=split(x)
        row=dict(j=v['i'],q=x['q'],problem=question,history=card[H],pred=x['prediction'])
        for source,arm in [('uniform','parent'),('equal','equal'),('math','math')]:
            s=v['scores'][source];r=t[arm];d=u[arm]
            assert r['text']==d['text']
            row[arm]=dict(text=d['text'],n=r['n'],hit=d['hit'],first=d['first'],stale=d['stale'],end=not r['unfinished'],
                score=vector(s).tolist() if s else None)
        row['same']=row['math']['text']==row['equal']['text']
        assert row['same']==(v['source']['math']==v['source']['equal'])
        if row['same']:assert row['math']['score']==row['equal']['score']
        allrows.append(row)
    assert len(allrows)==140 and sum(z['same'] for z in allrows)==7
    template=Path(__file__).with_name('answers.html')
    blob=json.dumps(allrows,ensure_ascii=False).replace('<','\\u003c')
    page=out/'单次生成与评分.html'
    page.write_text(template.read_text('utf8').replace('ROWS_HERE',blob),'utf8')
    assert page.read_text('utf8').count('<script>')==1
    save(out/'done.json',dict(entry=sha(Path(__file__)),html=sha(page),n=140,template=sha(template),scores=sha(scores/'paired.jsonl')))
if __name__=='__main__':build(BASE/sys.argv[1],BASE/sys.argv[2])
