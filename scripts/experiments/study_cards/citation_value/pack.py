"""Freeze distinct public replies and labels for audit before reading scores."""
from ..time_binding.pack import BASE as TB,PREV as MW,Path,Tokenizer,sha,save,load,read,write,sys,facts,prompt
from ..time_binding.relevance import examine
from ..math_weight.pack import verify
from ..lesson_rank import pack as lr
from ..dual_transfer import pack as du
from ..harness.learn import mentioned
from ...tutor_repair.task import status
import random,hashlib,re
from collections import Counter
BASE=TB.parent/'citation_value_20261216_r1'
MODEL='a09a35458c702b33eeacc393d103063234e8bc28'
HISTORY=re.compile('之前|刚才|刚刚|以前|曾经|先前|上次|上回|上节|上一[题次回道节]|那(一)?道|那(个|题|次)|当时|过的|做[得对错]过|做过|学过|练过|遇到过|记得|掌握了|表现|做得|熟悉|过去|前面|印象|遗忘|忘了|又遇到|还会|回忆|记忆|已经会|已经能|以往|原先|上道|早先|前几|之前|回想|前一|当初|还记|那时|老朋友|熟练|历史')
def key(text):return hashlib.sha256(text.encode('utf8')).hexdigest()
def label(x,text):
    cid,good,bad=facts(x)
    ids=mentioned(text)-{cid}
    if ids:return 'number'
    if HISTORY.search(text) or re.search(r'题\s*\d{3,5}|第\s*\d{3,5}\s*题',text):return 'cue'
    return 'review'
def sources():
    src=[]
    a=load(du.PACK/'manifest.json')
    b=verify(du.BASE/'pack01')
    assert lr.NAMES==a['names']
    for i,f in enumerate([*lr.FOLDERS,*du.FOLDERS[1:]]):
        name=f.name if i!=10 else 'order314'
        cfg=load(f/'generate/config.json')
        assert cfg['base_revision']==MODEL and cfg['greedy'] and cfg['max_new_tokens']==192
        file=f/'generate/responses.jsonl'
        assert sha(file)==(a['sources'][f.name]['dev'] if i<6 else b['models'][f.name]['text'])
        src.append((name,file,cfg['batch_size']))
    fit=MW/'fit01/result'
    ok=load(MW/'audit_fit01/verified.json')
    assert ok['ok'] and ok['done']==sha(fit/'done.json')
    verify(fit)
    cfg=load(fit/'config.json')
    assert cfg['dev']==192 and cfg['base']==MODEL
    for name in ['equal','math']:src.append((name,fit/(name+'_dev.jsonl'),cfg['generation_batch']))
    assert len(set(n for n,_,_ in src))==14
    return src
def run(out):
    out.mkdir()
    src=sources()
    dev=read(TB/'full_panel01/dev.jsonl')
    assert sha(TB/'full_panel01/dev.jsonl')==load(TB/'full_panel01/manifest.json')['files']['dev.jsonl']
    assert len(dev)==140 and verify(TB/'limits03')
    limits=read(TB/'limits03/paired.jsonl')
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    rows=[];blind=[]
    for j,(x,z,*replies) in enumerate(zip(dev,limits,*(read(f) for _,f,_ in src),strict=True)):
        assert x['id']==z['id'] and x['prompt']==prompt(tok,x['public'])
        assert examine(x,dict(refs=[]))[0]['possible']==z['possible']
        uniq={}
        for (name,_,_),r in zip(src,replies,strict=True):
            assert all(r[k]==x[k] for k in ('id','prompt','prediction'))
            t=r['content'];h=key(t)
            assert len(r['tokens'])<=192 and tok.decode(r['tokens'])==t
            if h not in uniq:
                item=dict(number=j+1,q=x['q'],id=x['id'],possible=z['possible'],tag=label(x,t),text=t,
                          digest=h,n=len(r['tokens']),sources=[],first=status(x,t)['first'])
                uniq[h]=item
                if item['tag']!='number':blind.append(dict(digest=h,text=t,number=j+1))
            assert uniq[h]['text']==t
            uniq[h]['sources'].append(name)
        rows.extend(uniq.values())
    assert len(set(x['id'] for x in rows))==140 and sum(len(x['sources']) for x in rows)==1960
    random.Random(1216).shuffle(blind)
    write(out/'anonymous.jsonl',[dict(item=i+1,**x) for i,x in enumerate(blind)])
    write(out/'rows.jsonl',rows)
    save(out/'done.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'预案.md'),sources={n:dict(file=str(f),sha=sha(f),batch=k) for n,f,k in src},n=len(rows),api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
    print('distinct',len(rows),'unnumbered',len(blind),Counter((x['possible'],x['tag']) for x in rows))
if __name__=='__main__':run(BASE/sys.argv[1])
