"""Check all actual actor updates, including the historical roles of tasks."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,unicodedata,re
from tokenizers import Tokenizer
from ..tutor_repair.task import read,rows,write,digest,add,split,q,H,facts
from ..tutor_handoff.pack import PACK,G
ROOT=Path('outputs/pa_opsd')
PRE=ROOT/'tutor_lineage_20261216_r1'
TOK=Path('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
def stem(item):
    raw=item.split('\n知识点:')[0].split('\n',1)[1]
    return re.sub(r'[\s$\u200b\u200d\ufeff]+','',unicodedata.normalize('NFKC',raw))
def elements(t):
    c,card,_=split(t)
    return [c,*card[H]]
def exposed(items):
    return {q(t) for t in items},{stem(t) for t in items}
def hits(t,s):
    return q(t) in s[0] or stem(t) in s[1]
def derive(folder):
    p=PRE/'panel01';a=PRE/'fit01/result'
    assert digest(p/'manifest.json')==read(a/'config.json')['input']
    for path,manifest in [(p,'manifest.json'),(a,'done.json')]:
        for file,value in read(path/manifest)['files' if path==p else 'hashes'].items():
            assert digest(path/file)==value
    train,dev,pairs=[rows(p/(k+'.jsonl')) for k in ['train','dev','dev_pairs']]
    tok=Tokenizer.from_file(str(TOK))
    assert len(train)==420 and len(dev)==140 and len(pairs)==22
    people=lambda group:{t['id'].split('||')[0] for t in group}
    assert people(train).isdisjoint(people(dev))
    direct=exposed([elements(t)[0] for t in train])
    assert not any(hits(elements(t)[0],direct) for t in dev)
    summary={};allcases=[];alltargets=set()
    for arm in ['live','frozen','once','plain']:
        cases=[]
        targets=set()
        for k in (1,2,3):
            tag=arm+str(k)
            xs=read(a/(tag+'_examples.json'))
            steps=[t for t in rows(a/'steps.jsonl') if t['tag']==tag]
            assert len(xs)==48 and len(steps)==6
            for j,x in enumerate(xs):
                st=steps[j//8]
                item=train[x['i']-1];assert x['id']==item['id'] and x['prompt']==item['prompt']
                assert st['batch'][j%8]==x['i'] and [w for w in st['labels'][j%8] if w>=0]==x['target']
                assert tok.decode(x['target'])==x['text'] and '['+x['h']+']' in x['text']
                assert x['h'] in facts(item)[1]|facts(item)[2]
                cases.append(item);targets.add(x['h'])
        allcases.extend(cases);alltargets.update(targets)
        summary[arm]=(cases,targets)
    summary['union']=(allcases,alltargets)
    summary['all420']=(train,set())
    report={}
    for arm,(cases,targets) in summary.items():
        seen=exposed([z for v in cases for z in elements(v)])
        history=exposed([z for v in cases for z in elements(v)[1:]])
        index=defaultdict(list)
        for v in cases:
            for z in elements(v)[1:]:index[q(z)].append(v['i'])
        records=[]
        for v in dev:
            c,*h=elements(v)
            r=dict(i=v['i'],q=q(c),old_id=q(c) in history[0],old_stem=stem(c) in history[1],
                   target=q(c) in targets,train_i=sorted(set(index[q(c)])),old=hits(c,history),
                   history_seen=any(hits(z,seen) for z in h))
            records.append(r)
            add(folder/(arm+'.jsonl'),r)
        clean=[v['i'] for v in records if not v['old']]
        strict=[v['i'] for v in records if not v['old'] and not v['history_seen']]
        matched=[(i,x) for i,x in enumerate(pairs) if x['no'] in clean]
        unseen=[i for i,x in matched if not hits(next(z for z in elements(dev[x['no']-1])[1:] if q(z)==x['h']),seen)]
        scores={}
        for model in ['parent','live3','frozen3','once3','plain3']:
            d=read(PRE/('eval01/'+model+'_claims.json'));r=read(PRE/('eval01/'+model+'_pairs.json'))
            assert [v['i'] for v in d]==list(range(1,141))
            assert [{z:t[z] for z in ['no','yes','current','h']} for t in r]==pairs
            scores[model]=dict(first_clean=sum(d[i-1]['ok'] for i in clean),first_strict=sum(d[i-1]['ok'] for i in strict),
                               both_clean=sum(r[i]['strict'] for i,x in matched),both_unseen=sum(r[i]['strict'] for i in unseen))
        report[arm]=dict(used=len({t['i'] for t in cases}),seen_as_history=sum(t['old'] for t in records),
             seen_by_id=sum(t['old_id'] for t in records),seen_by_stem=sum(t['old_stem'] for t in records),
             target=sum(t['target'] for t in records),clean=len(clean),strict=len(strict),current_pairs=len(matched),
             unseen_pairs=len(unseen),scores=scores)
        if arm in ['live','union','all420']:print(arm,report[arm])
    write(folder/'counts.json',report)
    return train,dev

def run(out):
    out.mkdir()
    train,dev=derive(out)
    forbidden=exposed([elements(v)[0] for v in dev])
    pool=defaultdict(list)
    for t in train:
        if not (facts(t)[1]|facts(t)[2]):continue
        if 'image_' in elements(t)[0] or any(hits(z,forbidden) for z in elements(t)):continue
        if '算式中' in elements(t)[0] and '除数应该' in elements(t)[0]:continue
        pool[facts(t)[0]].append(t)
    selected=[]
    for key,g in sorted(pool.items()):
        if len(g)<4:continue
        assert len({stem(elements(t)[0]) for t in g})==1
        for j,v in enumerate(g[:4]):
            row=dict(v,role=['source','studentA','studentB','confirm'][j],current=key)
            selected.append(row)
            add(out/'train.jsonl',row)
    for t in dev:add(out/'dev.jsonl',t)
    assert len({v['id'] for v in selected})==len(selected)
    assert all(not any(hits(z,forbidden) for z in elements(v)) for v in selected)
    print(len(selected),[x['current'] for x in selected[::4]])
    write(out/'manifest.json',dict(entry=digest(__file__),files={f.name:digest(f) for f in out.glob('*.jsonl') if f.name in ['train.jsonl','dev.jsonl']},
             previous=digest(PRE/'panel01/manifest.json'),fit=digest(PRE/'fit01/result/done.json'),n=len(selected)))
if __name__=='__main__':run(Path(sys.argv[1]))
