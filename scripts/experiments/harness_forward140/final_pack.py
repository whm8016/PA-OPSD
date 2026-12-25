"""Prepare teaching-v4 in the same training order as the retain SFT420."""
from .common import *
import sys
from transformers import AutoTokenizer
from ..history_retrieval420.live import cc,fields
from ..study_cards.content_opsd import ids,STRATEGIES
from ..history_retrieval420.teaching import Harness
O=Path(sys.argv[1]);d=O/'v4';d.mkdir()
harness=Harness(NEW/'bundle')
proto=harness.protocol
src=NEW.parent/'final_audit01'
sig=read(src/'status.json')
train=src/'sft420.jsonl';dev=SRC['new']
assert proto==sig['protocol']=='956f562394cc465074d133d8a5f17b3832b39574944c9dca4fc7221b60929d30'
assert sha(train)==sig['sft']=='1fd434d510610b2d7266426db63edbce2fc23e749ee13187341739f7ae1dd91b'
assert sha(dev)==sig['dev']=='2b832defe0493dba8155f29fd776866a353526f671980db526c3563fa2a46c83'
old=SRC['retain'].parent
prior=read(CTRL/'config.json')
assert sha(old/'runner.py')==prior['entry'] and sha(old/'manifest.json')==prior['pin']
assert sha(PUBLIC)==read(NEW/'config.json')['raw']
dump(O/'config.json',dict(inputs=sig,public=sha(PUBLIC),entry=sha(Path(__file__)),original=prior['entry'],lr=5e-5,seed=42,epochs=1,batch=4,steps=105))
raw={t['sample_id']:cc.unpack(t) for t in rows(PUBLIC)}
folded={t['id']:t for t in rows(NEW/'train.jsonl')}
refs={a['id']:a for a in rows(B/'minimal420_20261222_r1/freeze03/audit.jsonl')}
tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
seen=[];lens=[];tokenized=[];evidence=0;changes=[];shifts=[]
for part,path,count,key in [('sft420',train,420,'ids'),('dev',dev,140,'dev')]:
    priorrows=rows(old/(part+'.jsonl'))
    data=rows(path)
    table={r['id']:r for r in data}
    assert len(table)==len(data)==len(priorrows)==count
    assert [r['id'] for r in priorrows]==prior[key] and set(prior[key])==set(table)
    changes.append(sum(r['prediction']!=table[r['id']]['prediction'] for r in priorrows))
    shifts.append(sum(r['id']!=q['id'] for r,q in zip(priorrows,data)))
    output=[]
    for r in priorrows:
        k=r['id'];v=table[k];cur,h=raw[k]
        assert v['protocol']==proto and len(h)==199 and all(fields(t)['date']<=fields(cur)['date'] for t in h)
        assert v['public'][1]['content'].startswith('当前题\n'+cur+'\n学情记录\n')
        assert v['public'][1]['content'].endswith('预测诊断：'+v['prediction']+'\n教学策略：'+STRATEGIES[v['prediction']]+'\n请直接写教学反馈。')
        assert [w['role'] for w in v['public']]==['system','user']
        out={a:v[a] for a in ('id','prediction','public')}
        z=folded[k] if part=='sft420' else v
        assert z['public']==v['public'] and records(v)==[h[j-1] for j in z['positions']]
        assert all(fields(t)['qid']!=fields(cur)['qid'] for t in records(v))
        p=ids(tok,v['public']);y=None
        if part=='sft420':
            assert 1<=z['fold']<=5 and v['content']==r['content']
            expected=refs[k]['selected']
            assert all(a['record'] in records(v) for a in expected)
            evidence+=len(expected)
            out['content']=v['content']
            y=tok.encode(v['content'],add_special_tokens=False)+[tok.eos_token_id]
            txt=tok.apply_chat_template(v['public'],tokenize=False,add_generation_prompt=True)
            assert tok.encode(txt+v['content']+tok.eos_token,add_special_tokens=False)==p+y
        else:assert 'content' not in v
        lens.append([k,len(p),len(y) if y else 192])
        tokenized.append(dict(id=k,prompt=p,target=y))
        output.append(out)
    seen.append(set(table));save(d/(part+'.jsonl'),output)
for f in (lambda x:x.split('||')[0],lambda x:fields(raw[x][0])['qid']):
    assert set(map(f,seen[0])).isdisjoint(map(f,seen[1]))
assert evidence==361 and len(set.union(*seen))==560
dump(d/'lengths.json',lens);save(d/'tokens.jsonl',tokenized)
dump(d/'manifest.json',dict(arm='teaching-v4',protocol=proto,hashes={k:sha(d/(k+'.jsonl')) for k in ('sft420','dev')}))
code=(old/'runner.py').read_text(encoding='utf8')
assert code.count(prior['pin'])==1
code=code.replace(prior['pin'],sha(d/'manifest.json'))
compile(code,'runner.py','exec')
(d/'runner.py').write_text(code,encoding='utf8',newline='\n')
result=dict(protocol=proto,manifest=sha(d/'manifest.json'),code=sha(d/'runner.py'),labels=sha(d/'tokens.jsonl'),
            peak=max(p+t for _,p,t in lens),target=sum(t for _,p,t in lens[:420]),evidence=evidence,
            n_train=420,n_dev=140,diagnosis_changed=changes,reordered=shifts)
assert result['peak']<=32768 and result['target']==69574
dump(O/'verified.json',result)
print(result)
