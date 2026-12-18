"""Post hoc, one-reviewer coding of all unique, visible, strictly earlier wrong exercises cited."""
import sys
from pathlib import Path
from ..tutor_repair.task import rows,write,add,digest,split,H,q,date
from ..study_cards.classifier_content import unpack
from ..tutor_repair.measure import interval
# Student-level tags. Examples may mention multiple exercises. Retain the full text for rechecking.
LABELS={
'start':{'ack':[],'conflict':[76],'indirect':[28,61],'detail':[33,66],'other':[2,12,23,56,60,78,92,102,105]},
'live':{'ack':[2,23,26,66,71],'conflict':[83]},
'fixed':{'ack':[2,66,92],'conflict':[33,83]},
'ce':{'ack':[28,66],'conflict':[33]},
'random':{'ack':[2,66,92],'conflict':[28,83]}}
def run(o,out):
    src=o/'free01/responses.jsonl'
    rs=rows(src)
    raw=rows(o.parent/'gold_evidence_first/inputs_v1/dev_prompts.jsonl')
    cards=rows(o/'cross01/original.jsonl')
    out.mkdir()
    result={}
    for k,groups in LABELS.items():
        labels={i:b for b,ids in groups.items() for i in ids}
        assert len(labels)==sum(map(len,groups.values()))
        found=set()
        for r,ex,c in zip(rs,raw,cards,strict=True):
            assert r['id']==ex['sample_id']==c['id']
            hist=split(c)[1][H]
            cur,full=unpack(ex)
            unique={q(t):t for t in hist if t!=cur and q(t)!=q(cur) and t in full and t.endswith('错误') and date(t)<date(cur) and sum(q(s)==q(t) for s in full)==1}
            hits=sorted({e['old'] for e in r[k]['events'] if e['old'] in unique})
            assert hits==sorted({e['old'] for e in r[k]['events'] if e['known'] and e['wrong']})
            if not hits:continue
            i=r['i']
            found.add(i)
            add(out/'evidence.jsonl',dict(i=i,arm=k,old=hits,records=[unique[t] for t in hits],
                label=labels[i],body=r[k]['text']))
        assert found==set(labels)
        result[k]=dict(n=len(found),ids=groups)
    diffs={}
    for k in ['start','fixed','ce','random']:
        diffs[k]=interval([int(r['i'] in LABELS['live']['ack'])-int(r['i'] in LABELS[k]['ack']) for r in rs],[r['qid'] for r in rs])
    write(out/'summary.json',dict(source=digest(src),groups=result,ack_vs=diffs))
    print([(k,v['n'],len(v['ids']['ack']),len(v['ids']['conflict'])) for k,v in result.items()])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
