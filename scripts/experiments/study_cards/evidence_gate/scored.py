"""Attach only the audited scores of identical production texts. No grade API."""
from .panel import BASE,Path,sys,verify,sha,load,save,read
from .blind import key
from ..harness.cross_scores import vector
import json

def encode(z):
    return json.dumps(z,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')

def run(out,view,stats,analysis):
    v=BASE/view;d=BASE/stats;f=BASE/analysis
    html=v/'什么时候引用旧题.html'
    src=verify(v)
    assert src['hashes'][html.name]==sha(html) and src['source']['audit_full01']==sha(BASE/'audit_full01/verified.json')
    check=verify(f)
    assert check['source']=={p:sha(d/p) for p in ['summary.json','paired.jsonl','recheck.json']}
    assert load(d/'recheck.json')['replay_requests']==0
    body=html.read_text('utf8')
    start=body.index('const payload=')+len('const payload=')
    end=body.index(';\nconst el=',start)
    records=json.loads(body[start:end])
    full=read(BASE/'audit_full01/paired.jsonl')
    assert sha(BASE/'audit_full01/paired.jsonl')==load(BASE/'audit_full01/verified.json')['hashes']['paired.jsonl']
    scores=read(d/'paired.jsonl')
    summary=load(d/'summary.json')
    for j,(z,x,row) in enumerate(zip(records,full,scores,strict=True),1):
        assert z['number']==x['number']==row['i']==j and row['id']==x['id'] and z['q']==x['q']==row['qid']
        for a in ('uniform','plain','paired'):
            whole=z['whole'][a]
            assert whole['text']==x[a]['text']
            value=vector(row['scores'][a])
            whole['rating']=None if value is None else value.tolist()
    for folder,blank in [('labels01',True),('math_labels01',False)]:
        assert verify(BASE/folder)['api']==0
        for y in read(BASE/folder/'rows.jsonl'):
            z=records[y['number']-1]
            a=y['arm']
            target=z['match'][a]['blank'] if blank else z['whole'][a]
            assert key(target['text'])==y['digest'] and 'review' not in target
            target['review']={k:y[k] for k in ('label','code','note')}
    metrics=load(BASE/'audit_full01/summary.json')
    assert sha(BASE/'audit_full01/summary.json')==load(BASE/'audit_full01/verified.json')['hashes']['summary.json']
    report=dict(scores=summary['arms'],safe=metrics['safe'],past=metrics['stale'],effects=load(f/'effects.json'))
    custom=Path(__file__).with_name('ratings.js')
    body=body[:start]+encode(records)+';\nconst report='+encode(report)+body[end:]
    for s,t in [('表中没有官方 Content 评分。','本表只查开头，原卡分数见上表。'),
            ('let data=[],mode=0;',custom.read_text('utf8')+'\nlet data=[],mode=0;'),
            ('else if(mode==1)h=full(x.whole[a]);','else if(mode==1)h=grade(x.whole[a])+full(x.whole[a])+reviewText(x.whole[a]);'),
            ('+paragraph(q.blank.text)','+paragraph(q.blank.text)+reviewText(q.blank)'),
            ("['全部 140 人',v=>true,0]","['全部 140 人',v=>true,1]"),
            ('<div class=box id=summary></div>','<div class=box id=board></div><details><summary>改号和撤卡的前 16 词元</summary><div id=summary></div></details>')]:
        assert body.count(s)==1,s[:40]
        body=body.replace(s,t)
    out.mkdir()
    h=out/html.name;h.write_text(body,'utf8')
    save(out/'done.json',dict(code=sha(Path(__file__)),js=sha(custom),api=0,
        source={p.name:sha(p/'done.json') for p in (v,f,BASE/'labels01',BASE/'math_labels01')},hashes={h.name:sha(h)}))
    print(len(records),h)
if __name__=='__main__':run(BASE/sys.argv[1],*sys.argv[2:])
