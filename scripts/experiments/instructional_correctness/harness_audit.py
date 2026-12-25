"""Offline IC input binding and high-Content case cross-check. No judge call."""
from pathlib import Path
import csv,hashlib,sys,json
from collections import Counter
from .prepare import messages,digest,sha,get,many,write,save,SYSTEM,URL,MODEL
B=Path('outputs/pa_opsd')
V=B/'teaching_v4_sft420_20261223_r1'
I=B/'ic_20261221_r1/prep04'
S=B/'sft_foundation23_20261223_r1'
def run(out):
    assert __debug__
    cfg=get(I/'config.json')
    files=[I/'jobs.jsonl',I/'panel.jsonl',V/'pack01/v4/dev.jsonl',V/'history01/annotated.jsonl',
           V/'score01/results.jsonl',V/'train01_formal/result/generate/responses.jsonl',S/'mathV401/review.jsonl']
    for p in files[:2]:assert sha(p)==cfg['files'][p.name]
    old,panel,dev,ann,grade,gen,review=map(many,files)
    assert len(dev)==140 and len(set(x['id'] for x in dev))==140 and cfg['prompt']==SYSTEM
    records={z['uid']:z['data'] for z in old}
    base=[x for x in panel if x['arm']=='base']
    params=dict(inputs={str(p):sha(p) for p in files},code=sha(Path(__file__)),system=SYSTEM,model=MODEL,url=URL,
        calls=0,mode='offline',generation_limit=192,review_limit=384,reference='archived official dev',arm='teaching-v4 first SFT420')
    save(out/'config.json',params)
    rows=[];req=[];flags=Counter()
    norm=lambda s:' '.join(s.split())
    for i,(x,a,t,y,w,h) in enumerate(zip(dev,ann,grade,gen,review,base,strict=True),1):
        assert len({e['id'] for e in [x,a,t,y,w,h]})==1 and a['i']==w['i']==h['i']==i
        assert a['content']==y['content'] and norm(a['content'])==norm(t['pred'])
        assert a['scores']==t['result']['scores']
        prompt=x['public'][1]['content'];cur,info=prompt.split('学情记录\n')
        card=json.loads(info.splitlines()[0])
        assert card['可引用历史']==a['history'] and card['原始历史位置']==a['positions']
        assert cur.strip()=='当前题\n'+a['current'] and w['prompt']==x['public']
        orig=records[h['uid']]
        assert orig['QUESTION']==cur.split('知识点:')[0].strip() and norm(orig['GOLD'])==norm(t['gold'])
        job=dict(QUESTION=orig['QUESTION'],HISTORY=a['history'],GOLD=orig['GOLD'],MODEL=y['content'])
        uid=digest(messages(job));req.append(dict(uid=uid,data=job))
        score=sum(a['scores'][k] for k in ['history_score','strategy_score','coherence_score','comprehension_score'])/4
        same=w['answer']==y['content']
        risk=a['category']=='无依据'
        math=w['math_error'] if same else None
        flags.update(high=score>=4,matched=same,high_matched=score>=4 and same,history_risk=risk,high_risk=score>=4 and risk,
                     high_math=score>=4 and bool(math),high_union=score>=4 and bool(math or risk),cached_uid=uid in records)
        rows.append(dict(i=i,id=x['id'],uid=uid,content_mean=score,ic=None,history=a['category'],history_note=a['note'],
                     math_review_matched=same,math_flag=math,math_note=w['note'] if same else '不同长度，未套用标注',
                     question=job['QUESTION'],reply=job['MODEL']))
    assert len(set(z['uid'] for z in req))==140
    write(out/'jobs.jsonl',req);write(out/'panel.jsonl',rows)
    with (out/'核对表.csv').open('x',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f);c.writerow(['开发序号','Content','IC（尚未评分）','历史核查','历史说明','数学复核原文相同','数学复核标记','复核备注','当前题','模型首答'])
        for row in rows:c.writerow([row['i'],*list(row.values())[3:]])
    save(out/'status.json',dict(flags=flags,ic_calls=0,ic_valid=0,n=len(req),content=sum(r['content_mean'] for r in rows)/len(rows),
         cases=[z['i'] for z in rows if z['content_mean']>=4 and (z['history']=='无依据' or z['math_flag'])],
         jobs=sha(out/'jobs.jsonl'),panel=sha(out/'panel.jsonl')))
    print(get(out/'status.json'))
if __name__=='__main__':run(Path(sys.argv[1]))
