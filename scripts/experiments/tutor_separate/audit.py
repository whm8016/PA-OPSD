"""Audit every information boundary and shuffle full transcripts without group names."""
from .sample import *
from ..tutor_branch.source import Tokenizer,TOK,key,truth
import ast,copy,hashlib
ARMS=['plain','rule','both','past','now','split']
TAGS=['past_all','past_only','now_all','now_only']
def methods(f):
    tree=ast.parse(Path(f).read_text(encoding='utf8'))
    tree.body=[x for x in tree.body if isinstance(x,ast.Assign) or getattr(x,'name',None) in ('notes','teacher')]
    out=dict(copy=copy);exec(compile(tree,str(f),'exec'),out)
    return out
def validate(t,tag,u):
    cur,old=t['public'][1]['content'].split('\n学情记录\n')
    card,tail=old.split('\n预测诊断：')
    target={'past_only':'学情记录\n'+card,'now_only':cur}.get(tag,cur+'\n学情记录\n'+card)
    assert u[1]['content']==target and len(u)==2
    assert '预测诊断：' not in target
def teacher_view(t,tag,w,bank,rule):
    initial=t['public']
    assert initial[1:]==w[1:]
    if tag=='plain':assert w==initial;return
    head=initial[0]['content']+'\n'+rule
    if tag=='rule':assert w[0]['content']==head;return
    p,n={'split':('past_only','now_only'),'past':('past_only','now_all'),'now':('past_all','now_only'),'both':('past_all','now_all')}[tag]
    assert w[0]['content']==head+'\n以下为待核查的备课笔记，有误则忽略。不要提到笔记。\n旧题笔记：'+bank[t['i'],p]+'\n当前题笔记：'+bank[t['i'],n]
def replay(file,ref,current,n):
    if file=='teacher':
        assert all(t['tag']=='split' for t in ref)
        by={(x['i'],x['tag']):x for x in current}
        assert len(by)==len(current)
        current=[by[t['i'],t['tag']] for t in ref]
    assert len(ref)==n and ref==current[:n]
def run(o,stage):
    o.mkdir();b=o.parent;d=b/stage;f=d/'result';src=b/(stage+'_in')
    ret=read(d/'returned.json');assert ret['rc']=='0' and ret['sha']==digest(d/'return.tar')
    m=read(src/'manifest.json');done=read(f/'done.json');c=read(f/'config.json')
    assert m['parent']==c['parent']==read(T/'capture02/result/config.json')['parent']
    assert c['plan']==m['plan']==digest(b/'预注册.md')
    assert stage==m['stage']==c['stage'] and c['lr']==0 and c['seed']==1216 and done['frozen']
    assert c['input']==digest(src/'manifest.json') and done['worker']==m['code']['worker.py']==digest(d/'worker.py')
    assert c['code'][0]==digest(d/'engine.py')==digest(T/'phase01/engine.py')
    assert done['plan_batch']==done['teacher_batch']==12
    for path,hs in [(f,done['hashes']),(src,m['files'])]:
        for n,h in hs.items():assert digest(path/n)==h
    fun=methods(d/'worker.py');tok=Tokenizer.from_file(str(TOK))
    probe=m['kind']=='probe'
    ts=rows(src/'panel.jsonl')[:12 if probe else 36]
    index={t['i']:t for t in ts}
    arms=['split'] if probe else ARMS
    if probe:
        pred=rows(f/'original.jsonl')
        assert len(pred)==16
        for t,r,z in zip(rows(src/'train.jsonl'),pred,rows(src/'ref.jsonl'),strict=True):
            assert r['id']==z['id']==t['id'] and r['tokens']==z['tokens'] and r['prompt']==t['prompt']
    notes=rows(f/'notes.jsonl');bank={}
    for r in notes:
        i,tag=r['i'],r['tag'];t=index[i];facts(t)
        assert tag in TAGS and r['public']==fun['notes'](t,tag)
        validate(t,tag,r['public'])
        assert all(x['content'] in tok.decode(r['prompt']) for x in r['public'])
        assert len(r['tokens'])<=96 and tok.decode(r['tokens'])==r['text']
        bank[i,tag]=r['text']
    assert len(bank)==len(notes)==4*len(ts)
    teachers=rows(f/'teacher.jsonl')
    pairs={(v['i'],v['tag']):v['public'] for v in teachers}
    assert len(pairs)==len(teachers)==len(arms)*len(ts)
    blind={};mapping=[];length={}
    for tag in arms:
        length[tag]=[]
        for j,(t,r) in enumerate(zip(ts,rows(f/(tag+'.jsonl')),strict=True)):
            i=t['i'];u=pairs[i,tag];y=r['content']
            teacher_view(t,tag,u,bank,fun['RULE'])
            assert r['id']==t['id'] and r['prediction']==t['prediction']
            assert all(v['content'] in tok.decode(r['prompt']) for v in u)
            if tag=='plain':assert t['prompt']==r['prompt']
            assert tok.decode(r['tokens'])==y and len(r['tokens'])<=192
            length[tag].append(len(r['prompt'])-len(t['prompt']))
            k=key(i,y);blind[k]=dict(i=i,key=k,text=y)
            mapping.append(dict(i=i,key=k,arm=tag,group='screen' if j<24 else 'confirm',q=t['current'],fit_seen=t['fit_seen'],alltext=t['alltext'],template=bool(truth(t,y)),limit=len(r['tokens'])==192))
    result=dict(passed=True,stage=stage,plan=m['plan'],restored=16 if probe else 0,api=0,n=len(mapping),unique=len(blind),length=length,
          note_limit=sum(len(v['tokens'])==96 for v in notes),empty=sum(not v['text'].strip() for v in notes),cut=sum(v['limit'] for v in mapping))
    if not probe:
        for file,n in [('notes',48),('teacher',12),('split',12)]:
            replay(file,rows(b/'probe01/result'/(file+'.jsonl')),rows(f/(file+'.jsonl')),n)
        ordered=list(blind.values());random.Random(7612).shuffle(ordered);ordered.sort(key=lambda x:x['i'])
        for j,v in enumerate(ordered,1):
            v['j']=j;add(o/'blind.jsonl',v)
        for v in mapping:add(o/'links.jsonl',dict(v,j=blind[v['key']]['j']))
        result.update(blind=digest(o/'blind.jsonl'),links=digest(o/'links.jsonl'))
    write(o/'passed.json',result)
    print({k:v for k,v in result.items() if isinstance(v,int)})
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
