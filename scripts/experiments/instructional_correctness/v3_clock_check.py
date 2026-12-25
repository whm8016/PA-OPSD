"""Timestamps for every identifiable numbered 'just now' mention, expanded to all matching events."""
from collections import Counter
import ast
from .v3_input import Path,sys,get,many,save,sha,write,pack,RAW,qid,csvrows,re
from .v3_metrics import tab
from .v3_evidence import delta
CURRENT={'r1-37','r1-117','r4-21','r4-108'}
EXTRAS={4:r'大宽.*看错',31:r'等差数列',59:r'127[=＝]9',109:r'平行四边形.*面积',113:'加油站',136:r'^\[448\]'}
def examine(out,tr,bind,ev):
    sources=[tr/'rows.jsonl',bind/'prefix.jsonl',ev/'evidence.jsonl',RAW/'links02/links.csv']
    assert sha(sources[0])==get(tr/'status.json')['rows'] and sha(sources[1])==get(bind/'status.json')['hashes']['prefix.jsonl']
    cfg=get(ev/'status.json')
    assert sha(sources[2])==cfg['rows'] and sha(sources[3])==cfg['inputs'][str(sources[3])]
    prefix={t['i']:t for t in many(sources[1])}
    facts={x['i']:x['time']for x in many(sources[2])if x['arm']=='raw'}
    links={t['组别'][0]+t['轮次']+'-'+t['行号']:t for t in csvrows(sources[3])}
    cases=many(sources[0])
    assert len(cases)==len(links)==1120
    details=[];groups={};full=Counter()
    for t in cases:
        k=t['key'];i=t['i'];a=links[k];p=prefix[i];cells=p['prefix']
        assert t['id']==p['id'] and t['current']==p['current'] and t['reply']==a['首答']
        words=list(re.finditer('刚才|刚刚',t['reply']))
        listed={(int(m[1:-1]),v) for m,v in ast.literal_eval(a['旧题及间隔秒'])}
        stat=groups.setdefault(k[:2],Counter())
        stat['n']+=1
        if not words:
            assert not listed
            continue
        stat['rows']+=1;stat['words']+=len(words)
        current=k in CURRENT
        if current:stat['current_only']+=1
        else:stat['past']+=1
        q={v for v,s in listed}
        how='未用题号定位'
        if q:
            assert not current
            assert all(any('['+str(v)+']' in t['reply'][s.start():s.end()+26]for s in words)for v in q)
            matched={j+1 for j,cell in enumerate(cells) if qid(cell) in q}
            assert listed=={(e['q'],delta(t['current'],e['text'])) for e in t['events'] if e['q']in q}
            assert q=={qid(cells[j-1]) for j in matched}
            how='题号'
        elif current:matched=set();how='指当前步骤'
        elif t['epoch']==4:
            matched={j+1 for j,c in enumerate(cells) if re.search(EXTRAS[i],re.sub(r'[$\s]','',c.split('知识点')[0]))}
            assert matched and set(facts[i]['pos'])<=matched
            how='第四轮原句补查'
        else:matched=set()
        events=[dict(pos=j,text=cells[j-1],gap=delta(t['current'],cells[j-1]),visible=any(z['pos']==j for z in t['events']))for j in sorted(matched)]
        times=sorted({e['gap'] for e in events})
        if q:stats=[stat]
        else:stats=[]
        if t['epoch']==4 and not current:stats.append(full)
        for w in stats:
            assert times and min(times)>=0
            w.update(dict(resolved=1,one_time=len(times)==1,one_occurrence=len(events)==1,exact_same=times==[0],
               different_times=len(times)>1,minimum_1h=times[0]>=3600,minimum_day=times[0]>=86400,
               single_time_1h=len(times)==1 and times[0]>=3600,any_1h=times[-1]>=3600))
        details.append(dict(key=k,how=how,excerpt=[t['reply'][max(0,m.start()-5):m.end()+48]for m in words],
           reply=t['reply'],card_times=sorted({x['gap']for x in events if x['visible']}),full_times=times,records=events))
    assert all(t['n']==140 for t in groups.values())and set(CURRENT)<={t['key'] for t in details}
    assert full['resolved']==85 and full['one_time']==82 and full['minimum_1h']==19
    assert [t['key']for t in details if t['key'].startswith('r4-') and len(t['full_times'])>1]==['r4-103','r4-109','r4-136']
    write(out/'details.jsonl',details)
    tab(out/'times.csv',[dict(代码=r['key'],方式=r['how'],附近原句=r['excerpt'],卡内间隔秒=r['card_times'],
        全前缀候选间隔秒=r['full_times'],候选原文=r['records'],首答=r['reply'])for r in details])
    save(out/'status.json',dict(by_group=groups,raw_e4_all=full,inputs={str(f):sha(f)for f in sources},
        code=sha(Path(__file__)),api=0,files={f.name:sha(f)for f in [out/'details.jsonl',out/'times.csv']}))
    print(pack(groups));print('E4',full)
if __name__=='__main__':
    out=Path(sys.argv[1]);examine(out,*(out.parent/k for k in sys.argv[2:]))
