"""Diagnostic flags only. No editing or rejection in official evaluations."""
import re,json,sys
from pathlib import Path
from .live_gpu import ROOT,dump,rows,sha
from ..diagnoser_evidence.evidence import fields
from ..study_cards.harness.learn import mentioned

def flags(current,history,records,text):
    q=fields(current)
    ids=mentioned(text)-{q['qid']}
    visible={fields(t)['qid'] for t in records}
    known={fields(t)['qid'] for t in history}
    prior={fields(t)['qid'] for t in history if fields(t)['date'] and fields(t)['date']<q['date']}
    tied={fields(t)['qid'] for t in history if fields(t)['date']==q['date']}
    conflict=[];possible=[]
    for k in ids&visible:
        states={fields(h)['result'] for h in records if fields(h)['qid']==k}
        ref=r'\['+re.escape(k)+r'\]'
        if states=={'错误'}:
            if re.search(r'(?:做对|答对|算对)的(?:那道题?)?'+ref+'|'+ref+r'[^。！？\n]{0,14}(?:算对了|做对了|答对了)',text):
                conflict.append(k)
            if re.search(ref+r'[^。！？\n]{0,16}(?:非常棒|很棒|出色|掌握|成功算出)',text):possible.append(k)
    return {'outside_card':sorted(ids-visible),'absent_prefix':sorted(ids-known),
            'absent_strict':sorted(ids-prior),'same_time_only':sorted((ids-prior)&tied),
            'check_correct':sorted(conflict),'check_praise':sorted(possible)}

def run(out,source,arms):
    reference={x['id']:x for x in rows(ROOT/'score01/dev420.jsonl')}
    from ..study_cards.classifier_content import unpack
    path_raw=ROOT/'pool01/dev.jsonl'
    raw={x['sample_id']:unpack(x) for x in rows(path_raw)}
    assert len(raw)==140 and set(raw)==set(reference)
    result={}
    for arm in arms:
        path=ROOT/source/(arm+'.jsonl')
        data=[]
        for x in rows(path):
            ref=reference[x['id']]
            cur,hist=raw[x['id']]
            assert len(hist)==199 and cur==ref['current']
            assert [h for h in hist if fields(h)['date']<fields(cur)['date']]==ref['history']
            check=flags(cur,hist,x['record'],x['text'])
            assert x['outside']==check['outside_card']
            data.append(dict(i=x['i'],id=x['id'],text=x['text'],flags=check))
        assert len(data)==140
        (out/f'{arm}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data),encoding='utf8')
        result[arm]={k:[x['i'] for x in data if x['flags'][k]] for k in check}
        print(arm,{k:len(v) for k,v in result[arm].items()})
    dump(out/'findings.json',result)
    dump(out/'config.json',dict(n=140,arms=arms,source=source,sha=sha(Path(__file__)),api=0,raw=sha(path_raw)))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
