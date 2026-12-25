"""Post-hoc audit. Never use dev labels to select records or fit the model."""
import csv,sys,re,json
from collections import Counter
from pathlib import Path
from .live_gpu import ROOT,rows,sha,dump
from ..study_cards.classifier_content import unpack
from ..diagnoser_evidence.evidence import fields
from ..study_cards.harness.learn import mentioned

EXTRA=re.compile(r'(?:第\s*)?(\d{2,5})\s*题|题号\s*(\d+)|题\s*(\d{2,5})|【(\d+)】')
def audit(out):
    source=ROOT/'pool01/dev.jsonl'
    frozen=ROOT/'score01/dev420.jsonl'
    raw={r['sample_id']:unpack(r) for r in rows(source)}
    data=rows(frozen)
    assert len(raw)==len(data)==len(set(x['id'] for x in data))==140
    dump(out/'config.json',dict(script=sha(Path(__file__)),source=sha(source),references=sha(frozen),api=0,extra=EXTRA.pattern))
    details=[]
    for x in data:
        cur,h=raw[x['id']]
        assert cur==x['current'] and len(h)==199
        f=fields(cur)
        past=[fields(t) for t in h]
        q=mentioned(x['raw'])-{f['qid']}
        more={next(k for k in m.groups() if k) for m in EXTRA.finditer(re.sub(r'\[\d+\]','',x['raw']))}-{f['qid']}-q
        prev={t['qid'] for t in past if t['date']<f['date']}
        ties={t['qid'] for t in past if t['date']==f['date']}-prev
        assert q&prev==set(x['prior']) and q&ties==set(x['same']) and not (q|more)-prev-ties
        gold=(q|more)&prev
        tied=(q|more)&ties
        evidence=[f"{j}位 {t['qid']} {t['date']} {t['result']}" for j,t in enumerate(past,1) if t['qid'] in q|more]
        c=x['choices']
        keep=set(c['retain'])
        assert set(c['old'])<=keep and keep<=prev
        missed={}
        for k in sorted(gold-keep):
            candidate=next((t for t in x['trace'] if t['qid']==k),None)
            if not candidate:reason='未进入初筛后的前四'
            elif not any(candidate['relation'][j] for j in (1,3,4)):reason='未通过补位条件'
            else:
                assert len(c['retain'])==4
                reason='保留原卡后满四条'
            missed[k]=reason
        group='严格在先' if gold else '仅同刻' if tied else '未识别出明确旧题号'
        result='无可评题号' if not gold else '全中' if not missed else '部分' if gold&keep else '全漏'
        details.append(dict(i=x['i'],id=x['id'],group=group,current=f['qid'],time=str(f['date']),prior=sorted(gold),
            tied=sorted(tied),extra=sorted(more),evidence=evidence,result=result,miss=missed,
            **{k:c[k] for k in ['old','legacy26','rank','retain']},quote=x['raw']))
    (out/'audit.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in details),encoding='utf8')
    with (out/'detail.csv').open('x',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow('序号 学生ID 分组 当前题 当前时间 严格在先 仅同刻 补识别 金标对应的原始记录 增强卡覆盖 漏题原因 原卡 重训26维 35维前三 增强卡 金标原话'.split())
        for x in details:
            w.writerow([' | '.join(v) if isinstance(v,list) else json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else v for v in x.values()])
    eligible=[x for x in details if x['prior']]
    s=dict(groups=Counter(x['group'] for x in details),coverage=Counter(x['result'] for x in details),
           counts=Counter(len(x['prior']) for x in details),prior=sum(len(x['prior']) for x in details),
           tied=sum(len(x['tied']) for x in details),extra=[x['i'] for x in details if x['extra']],
           misses=Counter(k for x in details for k in x['miss'].values()),methods={})
    for arm in ('old','legacy26','rank','retain'):
        g=[set(x['prior']) for x in eligible]
        c=[set(x[arm]) for x in eligible]
        s['methods'][arm]=dict(cards=sum(bool(x[arm]) for x in details),offers=sum(len(x[arm]) for x in details),
            hit=sum(len(a&b) for a,b in zip(g,c)),any=sum(bool(a&b) for a,b in zip(g,c)),
            all=sum(a<=b for a,b in zip(g,c)),exact=sum(a==b for a,b in zip(g,c)))
    print(s)
    dump(out/'summary.json',s)
if __name__=='__main__':audit(Path(sys.argv[1]))
