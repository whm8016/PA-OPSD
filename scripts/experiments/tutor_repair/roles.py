"""Post-hoc reference audit only. No training, sampling or calls to a judge."""
from collections import Counter
from pathlib import Path
import sys
from .task import REF, add, date, q, rows, write, read
from ..study_cards.classifier_content import unpack
from .measure import interval

def run(o,out):
    out.mkdir()
    root=o.parent/'gold_evidence_first/inputs_v1'
    dev={x['sample_id']:x['target'] for x in rows(root/'dev_references.jsonl')}
    meta=read(o/'panel02/meta.json')
    answer={}
    examples=rows(o/'scores01/cases.jsonl')
    for tag,f in [('train','sft_legacy'),('dev','dev_prompts')]:
        count=Counter()
        for i,x in enumerate(rows(root/(f+'.jsonl'))):
            cur,h=unpack(x)
            assert len(h)==199
            key=x['sample_id']
            m=meta[key]
            assert m['split']==tag and m['qid']==q(cur)
            target=(dev[key] if tag=='dev' else x['teacher_privileged']['gold_reference'])['content']
            records=[]
            for ref in sorted(set(REF.findall(target))-{q(cur)}):
                past=[t for t in h if q(t)==ref and date(t)<date(cur)]
                if not past: continue
                results={t[-2:] for t in past}
                kind='wrong' if results=={'错误'} else 'right' if results=={'正确'} else 'mixed'
                records.append(dict(ref=ref,kind=kind,n=len(past),visible=ref in m['good']+m['bad']))
            counts=Counter(q(t) for t in h)
            unique=[r for r in records if counts[r['ref']]==1]
            if tag=='dev':
                assert key==examples[i]['live']['id']
                assert set(r['ref'] for r in unique)==set(examples[i]['live']['refs'])
            count['n']+=1
            for name,side in [('full',records),('once',unique),('card',[r for r in unique if r['visible']])]:
                kinds={r['kind'] for r in side}
                if kinds:
                    count[name+'_any']+=1
                    count[name+'_with_wrong']+=int('wrong' in kinds)
                    count[name+'_only_wrong']+=int(kinds=={'wrong'})
                    count[name+'_only_right']+=int(kinds=={'right'})
            add(out/(tag+'.jsonl'),dict(i=i+1,id=key,qid=q(cur),references=records,text=target))
        answer[tag]=dict(count)
    grades=rows(o/'content01/paired.jsonl')
    for v in 'ATB':
        raw=rows(o/f'claims02/start_{v}.jsonl')
        for name in ['start','live','fixed','random','rule']:
            c=rows(o/f'claims02/{name}_{v}.jsonl')
            delta=[]; high=[]; ids=[]
            for j,(a,b,g,t) in enumerate(zip(raw,c,grades,examples,strict=True)):
                assert a['i']==b['i']==j+1 and g['id']==t[name]['id']
                delta.append(b['positive_wrong_full']-a['positive_wrong_full'])
                if b['positive_wrong_full']:
                    ids.append(j+1)
                    if v=='A' and name in g and g[name]['history_score']>=4: high.append(j+1)
            answer[name+'_'+v]=dict(ids=ids,high=high if v=='A' and name in grades[0] else None,
                delta=interval(delta,[r['qid'] for r in grades]))
    write(out/'summary.json',answer)
    print(answer['train'],answer['dev'])
    for v in 'ATB':print(v,answer['live_'+v])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
