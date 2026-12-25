"""Check exact SFT targets. Descriptive patterns only, never used to score generation."""
from collections import Counter,defaultdict
from .v3_input import Path,sys,RAW,V4,B,get,many,card,qid,sha,write,save,pack,re
from .v3_metrics import tab
PATTERN={
 'bracket':r'\[\d+\]','recent':r'刚刚|刚才','mastery':'掌握','affirm_string':'做对|答对',
 'negative_string':'做错|答错|(?:没|未).{0,3}?(?:做对|答对)','previous_that':'之前那道',
 'praise':'做得很棒|做得非常棒','literal_you':'你做对了'}
def cues(s):
    return {k:bool(re.search(v,s)) for k,v in PATTERN.items()}

def run(out,bind,ev):
    src=[RAW/'pack02/init/sft420.jsonl',V4/'pack01/v4/sft420.jsonl',B/'gold_card_audit_20261224_r1/v4_01/rows.jsonl',
        bind/'panel.jsonl',ev/'evidence.jsonl']
    cfg=get(bind/'status.json')
    assert [sha(f) for f in src[:2]]==[cfg['input'][a+'sft420'][1] for a in ['raw','clean']]
    assert sha(src[3])==cfg['hashes']['panel.jsonl'] and sha(src[4])==get(ev/'status.json')['rows']
    x,y,a,p,e=[many(f) for f in src]
    rows=[]
    seen=defaultdict(Counter)
    targets=defaultdict(list)
    chosen=defaultdict(Counter)
    counts=defaultdict(Counter)
    sums=Counter()
    marks=[]
    for i,(u,v,z) in enumerate(zip(x,y,a,strict=True),1):
        assert z['i']==i and z['id']==u['id']==v['id']
        assert u['public']==v['public'] and z['gold']==u['content'] and z['revised']==v['content']
        q,c=card(v)
        assert q==z['current'] and c['可引用历史']==z['shown'] and c['原始历史位置']==z['positions']
        assert all(s in z['shown'] for s in z['evidence'])
        shown=z['shown'];ref=z['evidence']
        wrong=any(t.endswith('错误') for t in ref)
        mixed=len({t[-2:] for t in ref})>1
        for t in shown:seen[qid(t)][t[-2:]]+=1
        for t in ref:
            chosen[qid(t)][t[-2:]]+=1
            targets[qid(t)].append(dict(i=i,result=t[-2:],reply=v['content']))
        raw=cues(u['content']);clean=cues(v['content'])
        rows.append(dict(i=i,current=q,old=u['content'],clean=v['content'],shown=shown,positions=z['positions'],
                         references=ref,wrong=wrong,mixed=mixed,raw_cues=raw,clean_cues=clean))
        if wrong:
            marks.append(dict(训练行=i,旧题记录=ref,清洗后全文=v['content'],其中有正确旧题=mixed,
               含做对或答对=clean['affirm_string'],含明确否定词=clean['negative_string']))
        for key,test in [('train_raw',raw),('train_clean',clean)]:
            counts[key].update(test)
        sums.update(dict(has_reference=bool(ref),events=len(ref),wrong_visible=any(t.endswith('错误') for t in shown),
                         wrong_selected=wrong,mixed=mixed,wrong_only=wrong and not mixed,wrong_events=sum(t.endswith('错误') for t in ref),
                         correct_events=sum(t.endswith('正确') for t in ref),any_wrong_with_negative=wrong and clean['negative_string'],
                         only_wrong_with_affirmative=wrong and not mixed and clean['affirm_string']))
    for t in p:
        counts['dev_'+t['arm']].update(cues(t['reply']))
    links=[]
    for t in e:
        if not t['outcome']:continue
        u,quote=t['outcome']
        s=t['evidence'][t['positions'].index(u)];q=qid(s)
        links.append(dict(开发行=t['i'],训练组=t['arm'],旧题号=q,事件=s,首答=t['reply'],原句片段=quote,
            明说做对=t['outcome_literal'],训练卡出现次数=dict(seen[q]),清洗示范中引用次数=dict(chosen[q]),训练引用=targets[q]))
    subset=[v for v in links if v['训练组']=='clean' and v['明说做对']]
    info=dict(n=len(rows),same_public=True,patterns=PATTERN,descriptive=counts,targets=sums,
              old_qids_both=sum(len(m)==2 for m in chosen.values()),old_qids_total=sum(bool(m) for m in chosen.values()),
              clean_literal_n=len(subset),never_visible=[v['开发行'] for v in subset if not v['训练卡出现次数']],
              never_selected=[v['开发行'] for v in subset if not v['清洗示范中引用次数']],
              files={str(f):sha(f) for f in src},code=sha(Path(__file__)))
    assert len(rows)==420 and len(marks)==45 and len(p)==420
    write(out/'targets.jsonl',rows)
    tab(out/'wrong_seen.csv',marks)
    tab(out/'e4_links.csv',links)
    save(out/'status.json',info)
    print(pack(sums),info['never_visible'],info['never_selected'],pack(counts))
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/n for n in sys.argv[2:]))
