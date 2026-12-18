"""Inspect originally deployed messages against strict personal histories. No grading."""
from pathlib import Path
import sys,re
from collections import Counter
from ..tutor_repair.task import H,read,rows,write,add,split,digest
from ..tutor_repair.measure import interval
from .replay import metadata,SRC,unpack
OLD=SRC.parents[1]/'tutor_claims_20261216_r1'
PAT=re.compile('已经掌握|已经学会|已经会|已经能|掌握得')
def inspect(body,when,h,shown):
    cat=Counter(r['key'] for r in h)
    linked={}
    for t in h:
        if t['key'] in shown and t['ts']<when and cat[t['key']]==1:
            linked[t['key']]=t
    hits=[]
    for sentence in re.split(r'[。！？\n；;!?]',body):
        strong=PAT.search(sentence)
        just=sentence.find('刚才')
        for m in re.finditer(r'\[(\d+)\]',sentence):
            e=linked.get(m[1])
            if not e:continue
            gap=(when-e['ts'])/3600
            errors=[z['key'] for z in h if e['ts']<z['ts']<when and z['topic']==e['topic'] and
                    len(z['topic'])==2 and not z['y'] and z['key']!=e['key']]
            hits.append(dict(key=e['key'],gap=gap,past=e['when'],strong=bool(strong),right=e['y'],
                recent=0<=just<m.start(),other_errors=errors,phrase=sentence))
    count=dict(strong=int(bool(PAT.search(body))),success_word=int(any(s['right'] and s['strong'] for s in hits)),
      subsequent=int(any(s['strong'] and s['right'] and s['other_errors'] for s in hits)),
      any_recent=int(any(s['recent'] for s in hits)),
      remote=int(any(s['recent'] and s['gap']>24 for s in hits)),
      far=int(any(s['recent'] and s['gap']>168 for s in hits)),
      near=int(any(s['recent'] and s['gap']<=1 for s in hits)))
    return dict(hits=hits,count=count)
def run(out):
    out.mkdir()
    assert read(OLD/'original01/verified.json')['ok']
    src=OLD/'free01/responses.jsonl'
    assert read(OLD/'manual02/summary.json')['source']==digest(src)
    cards=rows(OLD/'cross01/original.jsonl')
    data=rows(SRC/'dev_prompts.jsonl')
    arms=['start','live','fixed','ce','random']
    scores={k:Counter() for k in arms}
    pairs=[]
    for r,e,c in zip(rows(src),data,cards,strict=True):
        assert r['id']==e['sample_id']==c['id']
        cur,orig=unpack(e)
        current,h,_=split(c)
        assert cur==current and len(orig)==199
        hist=[metadata(a) for a in orig]
        visible={metadata(t)['key'] for t in h[H] if t in orig}
        assert all(t in orig for t in h[H])
        t=metadata(cur)
        record=dict(i=r['i'],qid=t['key'],when=t['when'])
        for k in arms:
            body=r[k]['text']
            res=inspect(body,t['ts'],hist,visible)
            record[k]=res
            scores[k].update(res['count'])
            for v in res['hits']:
                if v['recent'] and v['gap']>24:
                    add(out/'check.jsonl',dict(i=r['i'],arm=k,when=t['when'],**v))
        add(out/'cases.jsonl',record)
        pairs.append(record)
    assert len(pairs)==140
    diff={}
    for base in ['start','fixed','random','ce']:
        diff[base]={k:interval([r['live']['count'][k]-r[base]['count'][k] for r in pairs],
            [r['qid'] for r in pairs]) for k in scores['live']}
    write(out/'summary.json',dict(source=digest(src),arms=scores,diff=diff))
    for k,v in scores.items():print(k,v)
if __name__=='__main__':run(Path(sys.argv[1]))
