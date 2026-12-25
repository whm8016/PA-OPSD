"""Freeze public inputs, tokenize and compare actual records, before any readout."""
from .common import *
import sys
from collections import Counter
from transformers import AutoTokenizer
from ..history_retrieval420.live import cc,fields
from ..study_cards.content_opsd import ids,STRATEGIES
out=Path(sys.argv[1])
assert read(CTRL.parent/'verified.json')['sha']==sha(CTRL/'adapter/adapter_model.safetensors')==PIN
assert sha(CTRL/'generate/responses.jsonl')==read(BASELINE/'source.json')['responses']
assert sha(SRC['old'])==read(OLD/'status.json')['dev']
assert sha(SRC['new'])==read(NEW/'status.json')['dev']
t=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
g=read(CTRL/'generate/config.json')
assert g['batch_size']==1 and g['greedy'] and g['max_new_tokens']==192
cfg=dict(base=g['base_revision'],adapter=PIN,config=sha(CTRL/'adapter/adapter_config.json'),
   old=sha(OLD/'bundle/binding.json'),new=sha(NEW/'bundle/binding.json'),sources={k:sha(v) for k,v in SRC.items()},
   script=sha(Path(__file__)),public=sha(PUBLIC),batch=1,limit=192,greedy=True,arms=list(SRC),
   gpu=PORTS,seed=42,guard='2 dev students across all three protocols on each device, then split paired students',updates=0)
dump(out/'config.json',cfg)
d={k:rows(v) for k,v in SRC.items()}
raw=rows(PUBLIC);assert len(raw)==560
dataset=[x['sample_id'] for x in raw]
assert dataset[420:]==read(BASELINE/'source.json')['ids']
assert len(set(dataset))==560
for fun in (lambda r:r['sample_id'].split('||')[0],lambda r:fields(cc.unpack(r)[0])['qid']):
    assert not set(map(fun,raw[:420]))&set(map(fun,raw[420:]))
before=rows(CTRL/'generate/responses.jsonl')
assert len(before)==140
prompts=[];checks=[];count=Counter()
for i,(item,control,a,b,ref) in enumerate(zip(raw[420:],d['retain'],d['old'],d['new'],before,strict=True)):
    cur,h=cc.unpack(item)
    assert item['sample_id']==control['id']==a['id']==b['id']==ref['id']
    assert a['prediction']==b['prediction'] and ref['prediction']==control['prediction']
    assert len(h)==199 and all(fields(u)['date']<=fields(cur)['date'] for u in h)
    sub={}
    for key,row in [('retain',control),('old',a),('new',b)]:
        pub=row['public']
        assert [v['role'] for v in pub]==['system','user'] and all(set(v)=={'role','content'} for v in pub)
        assert pub[1]['content'].startswith('当前题\n'+cur+'\n学情记录\n')
        history=records(row)
        assert all(v in h for v in history)
        if key!='retain':
            assert history==[h[j-1] for j in row['positions']]
            assert row['protocol']==cfg[key]
            assert pub[1]['content'].endswith('预测诊断：'+row['prediction']+'\n教学策略：'+STRATEGIES[row['prediction']]+'\n请直接写教学反馈。')
        enc=ids(t,pub)
        if key=='retain':assert enc==ref['prompt']
        assert 0<len(enc)<=32768-192
        sub[key]=dict(public=pub,prediction=row['prediction'],prompt=enc)
        count[key+'_shown']+=len(history)
    prompts.append(dict(i=i,id=a['id'],arms=sub))
    count.update(n=1,diag_change=control['prediction']!=a['prediction'],card_order_changed=records(a)!=records(b),
        card_set_changed=set(records(a))!=set(records(b)),first_change=records(a)[:1]!=records(b)[:1])
    checks.append(dict(id=a['id'],qid=fields(cur)['qid'],port=PORTS[i%2],length={k:len(v['prompt']) for k,v in sub.items()}))
save(out/'local.jsonl',prompts);save(out/'manifest.jsonl',checks)
for port in PORTS:
    for stage in ('probe','full'):
        packet=[]
        for x,c in zip(prompts,checks,strict=True):
            i=x['i']
            if stage=='probe':
                if i>=2:continue
                order=['retain','old','new']
            else:
                if c['port']!=port:continue
                order=['old','new'] if i//2%2==0 else ['new','old']
            for k in order:
                packet.append(dict(id=x['id'],i=i,arm=k,**x['arms'][k]))
        assert len(packet)==(6 if stage=='probe' else 140)
        save(out/f'{stage}{port}.jsonl',packet)
count['topics']=len({q['qid'] for q in checks})
dump(out/'status.json',dict(counts=count,hashes={f.name:sha(f) for f in out.glob('*.json*')}))
print(count)
