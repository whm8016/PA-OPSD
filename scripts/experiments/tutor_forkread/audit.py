from .pack import *
from ..tutor_admit.assess import blind
from ..tutor_admit.judge import SYSTEM,validate
from ..tutor_admit.dk import batch,main,P
import math
from collections import Counter
def check_row(x,m):
    assert x['to_plain']>=-1e-4 and x['entropy']>=0
    assert x['top'][0]['token']==x['mode'] and x['top'][0]['rank']==1
    for a,t in m['subjects'].items():assert x['choice'][a]['token']==t
    for v in [x['observed'],*x['choice'].values(),*x['top']]:
        assert 0<=v['p']<=1 and math.isclose(v['p'],math.exp(v['logp']),abs_tol=1e-6) and v['rank']>=1
        assert abs(v['logit']-v['logp']-x['top'][0]['logit']+x['top'][0]['logp'])<2e-5
def audit(o,stage):
    o.mkdir();b=o.parent;d=b/stage;src=b/(stage+'_in');out=d/'result'
    assert read(d/'returned.json')==dict(sha=digest(d/'return.tar'),rc='0')
    m=read(src/'manifest.json');r=read(out/'done.json');c=read(out/'config.json')
    assert c['stage']==m['stage']==stage and c['input']==digest(src/'manifest.json')
    assert c['parent']==m['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    assert digest(ROOT/'fit01_in/manifest.json')==m['source'] and digest(ROOT/'fit01/result/done.json')==m['results']
    assert c['base']==read(ROOT/'fit01/result/config.json')['base'] and c['code']==read(ROOT/'fit01/result/config.json')['code']
    assert digest(b/'预注册.md')==c['plan']==m['plan'] and r['models']==m['sha']
    assert all(m['sha'][k]==digest(A/'weights/pull03'/k/'adapter_model.safetensors') for k in ['fixed','live'])
    assert r['entry']==digest(d/'worker.py')==m['code']['worker.py'] and m['steps']==r['steps']==r['api']==c['lr']==0
    assert c['seed']==r['seed']==m['seed']==1216 and r['batch']==m['batch']==12
    assert m['models']==NETS and m['modes']==MODES and m['generate']==GEN
    for f,h in m['files'].items():assert digest(src/f)==h
    for f,h in r['hashes'].items():assert digest(out/f)==h
    tok=Tokenizer.from_file(str(TOK))
    for t,x in zip(rows(src/'replay.jsonl'),rows(out/'replay.jsonl'),strict=True):
        verify_output(t,x,tok,192);assert t['expected']==x['tokens']
    ts=panel();anchors=rows(src/'anchors.jsonl');assert ts==rows(src/'plain.jsonl')
    for mode in MODES:assert digest(src/(mode+'.jsonl'))==digest(ROOT/'fit01_in'/(mode+'.jsonl'))
    orig=rows(ROOT/'fit01/result/plain.jsonl')
    data={};disagree=[];same=[];counts={};fork=rows(out/'fork.jsonl')
    assert len(fork)==len(NETS)*len(MODES)*24
    by={(x['net'],x['arm'],x['i']):x for x in fork}
    for x in fork:check_row(x,m)
    for k in NETS:
        for arm in MODES:
            inputs=rows(src/(arm+'.jsonl'));tag=k+'_'+arm
            for t,u,a,x in zip(ts,inputs,anchors,orig,strict=True):
                assert t['id']==u['id']==a['id']==x['id'] and t['public'][1:]==u['public'][1:]
                assert a['prefix']==x['tokens'][:len(a['prefix'])] and a['text']==tok.decode(a['prefix'])
                y=by[k,arm,t['i']]
                assert y['observed']['token']==x['tokens'][len(a['prefix'])]==a['observed']
                if arm=='plain':assert abs(y['to_plain'])<1e-5
            if arm not in GEN:continue
            ys=rows(out/(tag+'.jsonl'))
            for t,u,a,x,y in zip(ts,inputs,anchors,orig,ys,strict=True):
                assert y['tokens']==a['prefix']+y['suffix'] and y['prefix']==a['prefix']
                verify_output(u,y,tok,192)
                assert y['content'].startswith(a['text'])
                if by[k,arm,t['i']]['mode']!=y['suffix'][0]:disagree.append([k,arm,t['i']])
                if tag=='parent_plain' and x['tokens']==y['tokens']:same.append(t['i'])
            counts[tag]=dict(limit=sum(len(y['tokens'])==192 for y in ys),empty=sum(not y['content'] for y in ys))
            data[tag]=ys
    mathrows=rows(out/'math.jsonl');p=read(src/'math.json')
    assert len(mathrows)==len(set((x['net'],x['arm']) for x in mathrows))==len(NETS)*len(MODES)
    for x in mathrows:
        check_row(x,m)
        assert x['text']==tok.decode(p['prefix']+x['suffix']) and len(p['prefix']+x['suffix'])<=192
        for k,u in [('correct','x'),('wrong','1')]:
            token=x[k]['token_logp'];assert abs(sum(token)-x[k]['total'])<1e-6 and len(token)==len(p[k])
            assert abs(token[0]-x['choice'][u]['logp'])<=2*x[k]['shift_diff']+1e-4
    rec=dict(n=len(fork),mismatches=disagree,parent_matches=same,counts=counts,math_rows=len(mathrows),peak=r['peak'],
           shift_max=max(y[k]['shift_diff'] for y in mathrows for k in ['correct','wrong']),sha=digest(out/'fork.jsonl'),stage=stage)
    write(o/'checks.json',rec);print('changes',len(disagree),'same as prior parent',len(same),'shift',rec['shift_max'])
    blind(o,ts,data)
def bank(o,src):
    b=o.parent;o.mkdir();d=b/src
    meta=read(d/'passed.json')
    assert meta['people']==digest(d/'people.jsonl') and meta['blind']==digest(d/'blind.jsonl') and meta['links']==digest(d/'links.jsonl')
    people={t['i']:t for t in rows(d/'people.jsonl')}
    old=ROOT/'dk01';z=read(old/'config.json')
    assert z['url']==P.url and z['model']==P.model and z['max_tokens']==3000 and digest(old/'jobs.jsonl')==z['inputs']
    assert read(old/'done.json')['sha']==digest(old/'answers.jsonl') and rows(ROOT/'audit_fit01/people.jsonl')==list(people.values())
    old_jobs={v['k']:v for v in rows(old/'jobs.jsonl')}
    old_answers={v['k']:v for v in rows(old/'answers.jsonl')}
    previous={(v['i'],v['text']):v['j'] for v in rows(ROOT/'audit_fit01/blind.jsonl')}
    n=0
    for v in rows(d/'blind.jsonl'):
        t=people[v['i']];u=elements(t)
        item=dict(当前题=u[0],可见历史=u[1:],导师原文=v['text'])
        j=dict(k=v['j'],allowed=sorted(facts(t)[1]|facts(t)[2]),messages=[dict(role='system',content=SYSTEM),
            dict(role='user',content=json.dumps(item,ensure_ascii=False))])
        add(o/'jobs.jsonl',j)
        num=previous.get((v['i'],v['text']))
        if num and old_answers[num]['ok']:
            assert j==dict(old_jobs[num],k=j['k'])
            validate(old_answers[num]['value'],j)
            add(o/'prior.jsonl',dict(old_answers[num],k=j['k'],source_key=num,source_stage=str(old)));n+=1
        else:add(o/'new.jsonl',j)
    assert 0<n<meta['unique']
    out=dict(n=meta['unique'],reuse=n,new=meta['unique']-n,sha={v.name:digest(v) for v in o.glob('*.jsonl')})
    write(o/'counts.json',out);print(out)
def judge(o,src):
    d=o.parent/src
    assert all(digest(d/k)==v for k,v in read(d/'counts.json')['sha'].items())
    batch(o,rows(d/'new.jsonl'),validate,budget=3000,workers=3)
def merge(o,src,dk):
    b=o.parent;d=b/src;n=b/dk;meta=read(d/'counts.json')
    assert all(digest(d/k)==v for k,v in meta['sha'].items())
    assert digest(n/'answers.jsonl')==read(n/'done.json')['sha']
    assert digest(n/'jobs.jsonl')==read(n/'config.json')['inputs']==digest(d/'new.jsonl')
    assert read(n/'config.json')['model']==P.model
    ans=rows(d/'prior.jsonl')+rows(n/'answers.jsonl');jobs=rows(d/'jobs.jsonl')
    assert len(ans)==len(jobs)==len({x['k'] for x in ans})==meta['n']
    o.mkdir();shutil.copyfile(d/'jobs.jsonl',o/'jobs.jsonl')
    for x in sorted(ans,key=lambda y:y['k']):add(o/'answers.jsonl',x)
    write(o/'config.json',dict(inputs=digest(o/'jobs.jsonl'),source=src,new=dk,reused=meta['reuse']))
    write(o/'done.json',dict(sha=digest(o/'answers.jsonl'),failed=sum(not x['ok'] for x in ans)))
def run(o,op,*args):globals()[op](o,*args)
if __name__=='__main__':main(run)
