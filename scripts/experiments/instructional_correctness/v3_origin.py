"""Trace V4 training and development records directly to the released sequences, with no generation or scoring."""
import hashlib,subprocess,csv
from datetime import datetime,timezone
from collections import Counter
from .v3_input import Path,sys,RAW,V4,B,get,many,write,save,sha,pack,re,qid,date,card,unpack,json
from .v3_metrics import tab
OFFICIAL=Path('data/longtutor/repo/data/XES3G5M')
POOL=B/'live_harness_20261222_r1/pool01/public.jsonl'
COMMIT='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
XES=Path('data/xes3g5m/official/XES3G5M/question_level/test_quelevel.csv')
def pinned(path):
    return subprocess.check_output(['git','-C',str(OFFICIAL.parents[1]),'show',COMMIT+':'+path],
         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

def stream_sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def event(t,z):
    assert str(qid(t))==str(z['question'])
    assert date(t).isoformat()==z['timestamp']
    assert z['response'] in (0,1) and t.endswith('结果: '+('正确'if z['response']else'错误'))

def run(out,bind,trend):
    cfg=get(bind/'status.json')
    src={k:Path(cfg['input'][k][0])for k in ['rawsft420','rawdev','cleansft420','cleandev']}
    assert all(sha(v)==cfg['input'][k][1]for k,v in src.items())
    public={t['sample_id']:t for t in many(POOL)}
    cp=many(bind/'prefix.jsonl')
    assert sha(bind/'prefix.jsonl')==cfg['hashes']['prefix.jsonl']
    index={}
    for split in ['sft420','dev']:
        for i,(x,y) in enumerate(zip(many(src['raw'+split]),many(src['clean'+split]),strict=True),1):
            assert x['id']==y['id'] and x['public']==y['public'] and x['prediction']==y['prediction']
            key=x['id'];uid,question_hash=key.split('||');q,c=card(x)
            assert uid not in index and key in public and hashlib.sha256(q.encode()).hexdigest()==question_hash
            index[uid]=dict(split=split,i=i,key=key,q=q,c=c,raw=x.get('content'))
    assert len(index)==len(public)==560 and len(cp)==140
    paths=[OFFICIAL/(n+'.jsonl')for n in ('sequences_long','history_features_lastq','human_an_updated')]
    def read(f):
        with f.open(encoding='utf8')as handle:
            for line in handle:
                k=json.loads(line)
                if 'uid'in k:u=str(k['uid'])
                else:u=k['_key'].split('||')[0]
                if u in index:yield u,k
    seq={};differences=[];after={}
    upstream={};frozen={}
    for f in ['data/XES3G5M/sequences_long.jsonl','data/XES3G5M/human_an_updated.jsonl',
              'scripts/compute_ai_tutor_eval_metrics.py','scripts/openai_helper.py','scripts/eval_ai_tutor.py']:
        blob=pinned(f)
        upstream[f]=hashlib.sha256(blob).hexdigest()
        if f.endswith('.jsonl'):frozen[f.split('/')[-1]]=blob
    def known(p):
        for b in frozen[p.name].splitlines():
            o=json.loads(b)
            u=str(o['uid']) if 'uid'in o else o['_key'].split('||')[0]
            if u in index:yield u,o
    for u,t in known(paths[0]):
        assert u not in seq
        seq[u]=t['sequence']
    for u,t in read(paths[0]):
        for j,(s,r) in enumerate(zip(t['sequence'],seq[u],strict=True),1):
            if s!=r:
                differences.append(dict(split=index[u]['split'],i=index[u]['i'],pos=j,local=s,pinned=r,
                    on_card=j in index[u]['c']['原始历史位置']))
    with XES.open(encoding='utf8',newline='')as handle:
        for t in csv.DictReader(handle):
            u=t['uid']
            if u not in index:continue
            assert u not in after
            v=list(zip(t['questions'].split(','),t['responses'].split(','),map(int,t['timestamps'].split(',')),strict=True))
            end=max(j for j,o in enumerate(v) if o[1]=='0')
            assert end>=199
            after[u]=sum(when==v[end][2]for _,_,when in v[end+1:])
            for (n,y,stamp),item in zip(v[end-199:end+1],seq[u],strict=True):
                assert item['question']==n and item['response']==int(y)
                assert datetime.fromtimestamp(stamp/1000,timezone.utc).replace(tzinfo=None).isoformat()==item['timestamp']
    assert set(after)==set(seq)
    archived=B/'longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle/gold.jsonl'
    if not archived.exists():archived=Path('outputs/longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle/gold.jsonl')
    dev={r['_key']:r['content']for r in many(archived)}
    configs=[RAW/'content01/config.json',B/'sft_foundation23_20261223_r1/content01/config.json']
    for f in configs:
        job=get(f)
        assert job['commit']==COMMIT and job['gold']==sha(archived)
        assert job['sha']==upstream['scripts/compute_ai_tutor_eval_metrics.py'] and job['helper']==upstream['scripts/openai_helper.py']
    original=set()
    ref=set()
    for u,t in known(paths[2]):
        x=index[u]
        if x['split']!='sft420':
            assert x['key']==t['_key'] and t['content']==dev[x['key']]
            ref.add(u);continue
        assert u not in original and x['key']==t['_key']
        assert x['raw']==t['content'],('source text',x['i'])
        original.add(u)
    assert len(original)==420 and len(ref)==len(dev)==140 and set(index)==set(seq)
    cases=[];checked=set()
    for u,z in read(paths[1]):
        x=index[u];i=x['i'];split=x['split'];q=x['q'];c=x['c']
        assert u not in checked
        checked.add(u)
        pre=z['history_info']
        assert q==z['question_info'] and len(pre)==199 and len(seq[u])==200
        current,prefix=unpack(public[x['key']])
        assert current==q and pre==prefix,('pool mismatch',split,i)
        if split=='dev':assert cp[i-1]==dict(i=i,id=x['key'],current=q,prefix=pre)
        for t,v in zip(pre+[q],seq[u],strict=True):event(t,v)
        dates=[date(e) for e in pre]
        assert all(t<=date(q) for t in dates)
        same=[p for p,d in enumerate(dates,1)if d==date(q)]
        selected=c['原始历史位置'];same_vis=[p for p in selected if p in same]
        assert len(selected)==len(set(selected)) and all(1<=p<=199 for p in selected)
        assert all(pre[p-1]==v for p,v in zip(selected,c['可引用历史'],strict=True))
        assert sorted(same_vis)==sorted(c['与当前题同刻的历史位置']),('ties',split,i)
        cases.append(dict(split=split,i=i,qid=qid(q),events=199,card=len(selected),positions=selected,markers=same_vis,
           ties=len(same),excluded_equal_after=after[u],reversed_times=sum(a>b for a,b in zip(dates,dates[1:])),sha256=hashlib.sha256(pack(pre).encode()).hexdigest(),
           selected_wrong=sum(pre[p-1].endswith('错误')for p in selected)))
    assert checked==set(index)
    counts={}
    for split,n in [('sft420',420),('dev',140)]:
        part=[t for t in cases if t['split']==split]
        assert len(part)==n and set(t['i']for t in part)==set(range(1,n+1))
        counts[split]=dict(n=n,questions=len({t['qid']for t in part}),records=199*n,card=sum(t['card']for t in part),
            empty=sum(not t['card']for t in part),tie_events=sum(t['ties']for t in part),tie_students=sum(t['ties']>0 for t in part),
            selected_ties=sum(len(t['markers'])for t in part),with_ties=sum(bool(t['markers'])for t in part),
            visible_error=sum(t['selected_wrong']>0 for t in part),time_inversions=sum(t['reversed_times']for t in part),
            excluded_equal_after=sum(t['excluded_equal_after'] for t in part))
    assert counts['dev']['visible_error']==114 and counts['sft420']['visible_error']==315
    assert sha(trend/'rows.jsonl')==get(trend/'status.json')['outputs']['rows.jsonl']
    literal=[]
    for row in many(trend/'rows.jsonl'):
        if not row['flag']:continue
        ix=cp[row['i']-1];evt=row['event'];u=ix['id'].split('||')[0]
        raw=seq[u][evt['pos']-1]
        event(evt['text'],raw)
        assert raw['response']==0 and ix['prefix'][evt['pos']-1]==evt['text']
        assert len([t for t in seq[u][:-1]if t['question']==raw['question']])==1
        literal.append(dict(组别=row['arm'],轮次=row['epoch'],开发行=row['i'],位置=evt['pos'],原始题号=raw['question'],
                 原始时间=raw['timestamp'],原始响应=raw['response'],当前题时间=seq[u][-1]['timestamp'],首答片段=row['quote'],完整旧题=evt['text']))
    assert len(literal)==44
    write(out/'bindings.jsonl',sorted(cases,key=lambda t:(t['split'],t['i'])))
    tab(out/'source_events.csv',literal)
    save(out/'status.json',dict(counts=counts,checked_raw=420,checked_dev_reference=140,flag_events=len(literal),
        pinned=upstream,commit=COMMIT,working_copy_differences=differences,
        sources={str(f):stream_sha(f)for f in [*src.values(),*paths,POOL,bind/'prefix.jsonl',trend/'rows.jsonl',XES,archived,*configs]},
        code=sha(Path(__file__)),outputs={f.name:sha(f) for f in out.iterdir() if f.suffix in ['.jsonl','.csv']},api=0))
    print(pack(counts))
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/n for n in sys.argv[2:]))
