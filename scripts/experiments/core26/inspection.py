"""Link the reviewed records to the 6x128 actual update logs without serving user data."""
from . import *
from .plan import DATA,SPECS,verify
from .learn import target
from copy import deepcopy
import json,sys,math
TRAINED=tuple(k for k in SPECS if k not in ("raw","b0"))
STOP={EOS,151643}

def pinned(folder,fn):
    d=R/folder;v=read(d/'verified.json')
    assert sha(d/fn)==v['files'][fn]
    return rows(d/fn)

def present(x,item,result,step,arm,tok,verdict):
    mode,online,extra=SPECS[arm];p=result
    masked=x['masked'] if mode=='first' else 0
    local=bool(x['first']) and mode=='first'
    actual=local and bool(x['pre'])
    assert item['id']==p['id'] and x['i']==item['i']==p['i']
    assert step['batch']==x['i']//4+1 and step['examples']==4 and step['updated']
    assert x['public']==item['public'][-1]['content']
    assert prompt(item['public'])==p['prompt'] and p['student_offset']==len(p['prompt'])-1
    assert (p['gold'],p['keep'])==target(item,mode)
    assert masked==p['keep'].count(0) and p['keep']==[0]*masked+[1]*sum(p['keep'])
    assert tok.decode(p['gold'][:masked])==(x['pre'] if actual else '')
    if local: assert p['gold'][masked:]==encode(x['first'])
    else: assert p['gold']==encode(x['target'])+[EOS]
    assert len(p['ce_gradient'])==len(p['gold'])
    assert all(v==0 for v in p['ce_gradient'][:masked]) and all(v>0 for v in p['ce_gradient'][masked:])
    assert p['ce_weight']==(.5 if online else 1) and p['kl_weight']==1-p['ce_weight']
    assert p['extra']==(extra and bool(x['feedback']))
    if online:
        t=deepcopy(item['teacher'])
        assert t[-1]['content']==x['public']+x['prep'] and (x['feedback'] or '')==(item['extra'] or '')
        if p['extra']: t[-1]['content']+=item['extra']
        assert prompt(t)==p['teacher'] and p['teacher_offset']==len(p['teacher'])-1
        assert p['kl_range']==[0,len(p['tokens'])] and len(p['kl_gradient'])==len(p['tokens'])
        assert all(v>0 for v in p['kl_gradient']) and step['teacher_logits_equal']
        assert tok.decode(p['tokens'],skip_special_tokens=True)==p['response']
        assert math.isclose(p['loss'],.5*(p['ce']+p['kl']))
        if x['first']:
            assert verdict['q']==str(x['qid']) and verdict['kind']==x['first_decision']
            assert verdict['truncated']==(p['tokens'][-1] not in STOP)
        else:assert not verdict
    else:
        assert not p['tokens'] and p['teacher'] is None and p['kl'] is None and p['loss']==p['ce']
    return dict(arm=arm,local=local,active=sum(p['keep']),masked=masked,teacher=len(p['teacher'] or []),
          sample=len(p['tokens'] or []),input=len(p['prompt']),ce=p['ce'],kl=p['kl'],loss=p['loss'],extra=p['extra'],
          text=p['response'],step=step['batch'],stop=p['tokens'][-1] in STOP if online else None,
          marked=verdict['mark'] if verdict else None)

def run(tag):
    spec=verify();dest=R/tag;dest.mkdir()
    source='audit_view01';info=read(R/source/'verified.json')
    assert info['source']==sha(S/'review.html') and info['data']==sha(DATA/'verified.json')
    original=pinned(source,'逐题.jsonl')
    proof=read(R/'full_check01/verified.json')
    logs={};steps={}
    for k in TRAINED:
        h=R/proof['runs'][k];v=read(h/'verified.json')
        assert sha(h/'verified.json')==proof['artifacts'][k] and v['teacher_unchanged']
        for name,db in [('rollouts.jsonl',logs),('steps.jsonl',steps)]:
            p=h/'result'/name;assert v['artifacts'][name]==sha(p);db[k]=rows(p)
        assert len(logs[k])==128 and len(steps[k])==32
    alerts={y['row']:y for y in pinned('quality01','alert.jsonl')}
    cand=pinned('quality01','candidate_only.jsonl')
    parents=pinned('parent01','details.jsonl')
    ver=read(R/'exposure01/verified.json')
    fn=R/'exposure01/verdicts.jsonl'
    assert ver['records']==sha(fn)
    outcomes={(y['i'],y['arm']):y for y in rows(fn)}
    assert len(outcomes)==116
    audits=pinned('audit02','audit.jsonl')
    assert len(audits)==len(original) and sum(z['demo_response']=='length' for z in audits)==13
    tok=engine()
    for i,(x,item,c,u) in enumerate(zip(original,rows(DATA/'fit.jsonl'),cand,parents,strict=True)):
        assert x['row']==i+1==u['i'] and x['i']==i and item['id']==c['id']==spec['fit'][i]
        assert x['qid']==qid(item)==u['q'] and x['first_decision']==item['kind']
        x['runs']={k:present(x,item,logs[k][i],steps[k][i//4],k,tok,outcomes.get((i,k))) for k in TRAINED}
        u0=audits[i]
        assert u0['id']==item['id'] and x['demo']==u0['raw_demo']
        assert item['teacher'][0]==item['public'][0] and len(item['public'])==2
        x['system']=item['public'][0]['content']
        x['demo_short']=u0['demo_response']=='length'
        assert x['demo_short']!=u0['demo_valid']
        x['guard']=None
        if (w:=alerts.get(i+1)):
            assert item!=c and w['old']==x['target'] and encode(w['new'])+[EOS]==c['full']
            assert item['teacher'][-1]['content'].endswith(w['before']) and c['teacher'][-1]['content'].endswith(w['after'])
            x['guard']={n:w[n] for n in ['discard','before','after','new']}
        else:assert item==c
        x['parent']={'text':u['old_text'],**u['parent']}
    assert len(original)==128 and len(alerts)==4
    assert sum(x['runs']['b6']['marked']=='S' for x in original)==3
    assert sum(x['runs']['b6']['sample'] for x in original)==15352
    lines(dest/'逐题.jsonl',original)
    file=S/'inspection.js';source_page=(S/'review.html').read_text('utf8')
    js=file.read_text('utf8')
    def once(a,b):
        nonlocal source_page
        assert source_page.count(a)==1
        source_page=source_page.replace(a,b)
    once('128 份教学材料中，哪些可以直接学？','128 份旧稿最后教给了模型什么？')
    once('默认显示第 72 人','另有 4 人在训练后发现旧题选项不足以评价表现，已标出备选改法。默认显示第 72 人')
    once("part('原始 DK 返回',x.demo)","part(x.demo_short?'原始 DK 返回 · 截断，未当作示范':'原始 DK 返回',x.demo)")
    once("fold('学生模型的实际输入',x.public)","fold('学生模型的系统提示和实际输入',x.system+'\\n\\n'+x.public)")
    once('自教师独有的复核信息','仅 B5、B6 自教师独有的复核信息')
    once('实际监督的片段','首错组直接监督的片段')
    once('采用原示范</option>', '采用原示范</option><option value="short">示范截断 13 份</option><option value="guard">旧题选项需复核 4 份</option><option value="again">B6 又犯同一处错 3 份</option><option value="same">起点引用同秒号 33 份</option>')
    once("f==='all'||","f==='all'||(f==='short'&&x.demo_short)||(f==='guard'&&x.guard)||(f==='again'&&x.runs.b6.marked==='S')||(f==='same'&&x.parent.same_time.length)||")
    once('x.first_review,x.feedback].join','x.first_review,x.feedback,x.runs.b6.text].join')
    once('function show(){',js+'\nfunction show(){')
    once(" if(x.changes?.length)", " if(x.guard)left+=candidate(x);\n if(x.changes?.length)")
    once(" if(x.first)right+='<section><h2>零更新", " right+=live(x);\n if(x.first)right+='<section><h2>零更新")
    once(" $('paper').innerHTML=", " left+=previous(x);\n $('paper').innerHTML=")
    once('</style>','.actual{font-size:14px;display:grid;grid-template-columns:1fr 1fr;gap:4px 10px;margin:8px 0}.actual div{background:#edf6f3;padding:6px 10px}.watch{background:#fffaf2}.watch summary{color:#845126}#auditStep select{max-width:100%;margin-bottom:10px}.actual strong{display:block;font-variant-numeric:tabular-nums}.report{margin-bottom:12px;font-size:15px}</style>')
    once('__DATA__',json.dumps(original,ensure_ascii=False).replace('<',r'\u003c'))
    (dest/'128份材料核验.html').write_text(source_page,'utf8')
    dump(dest/'verified.json',dict(n=128,entries=768,online=512,api=0,model_updates=0,
         data=sha(DATA/'verified.json'),files={f.name:sha(f) for f in dest.iterdir()},
         inputs={n:sha(R/n/'verified.json') for n in (source,'audit02','full_check01','quality01','parent01','exposure01')},
         program=sha(__file__),view=sha(file),template=info['source']))
    print('128 archived training records and 768 actual student examples linked')
if __name__=='__main__':run(*sys.argv[1:])
