"""Fixed reader and mathematics-only transfer. Absolutely no scorer or external service."""
from .common import *
from . import ship
from .ship import remote
from .prepare import prompt
from .. import BASE,PARENT,PANEL,START
import tarfile, io
from tokenizers import Tokenizer

BUNDLE=BASE/'plan_bridge_20261216_r1/train.tgz'
BUNDLE_SHA='48aeac8b39ab03cb7e4693d16dd25932c4d0c17892107b9daF761F423BEF91ED'.lower()
PLAN='正文中的数学步骤约定.md'
ENDING='请直接写教学反馈。'
def isolate(p):
    assert sha(BUNDLE)==BUNDLE_SHA
    names={}
    with tarfile.open(BUNDLE,'r:gz') as a,tarfile.open(p,'x') as d:
        for item in a:
            if not (item.name.endswith('.py') or item.name=='pin/base_verification.json'):continue
            assert item.isfile() and '..' not in Path(item.name).parts and not Path(item.name).is_absolute()
            data=a.extractfile(item).read()
            if item.name.endswith('.py'):
                assert item.name.startswith('scripts/') or item.name in ('data_collator.py','opsd_trainer.py','pa_opsd_collator.py')
                compile(data,item.name,'exec')
            entry=tarfile.TarInfo(item.name);entry.size=len(data)
            assert entry.name not in names
            names[entry.name]=hashlib.sha256(data).hexdigest()
            d.addfile(entry,io.BytesIO(data))
    assert 'scripts/experiments/study_cards/grounded_opd/order_readout.py' in names
    return names

def originals():
    panel=rows(PANEL/'dev.jsonl')
    resp=rows(PARENT/'generate/responses.jsonl')
    assert sha(PANEL/'dev.jsonl')==read(PANEL/'manifest.json')['hashes']['dev']
    assert sha(PARENT/'generate/responses.jsonl')==read(PARENT/'verified.json')['sha256']
    assert sha(PARENT/'adapter/adapter_model.safetensors')==START
    people=rows(prior('replica01','samples.jsonl'))[-140:]
    tok=Tokenizer.from_file(str(TOK))
    assert len(panel)==len(resp)==len(people)==140
    for x,y,z in zip(panel,resp,people,strict=True):
        assert x['id']==y['id']==z['id'] and x['prediction']==y['prediction']
        assert x['public'][-1]['content'].endswith(ENDING)
        assert prompt(tok,x['public'])==y['prompt']
    return {u['u']:(x,y) for x,y,u in zip(panel,resp,people,strict=True)}

def talk(prev,role,equation):
    if role is None:return prev
    # The old public state and the diagnosis/strategy text remain byte-for-byte identical.
    assert prev[-1]['content'].endswith(ENDING)
    line='内部备课。设'+role+'为 x。'
    if equation is not None:line+='候选方程为「'+equation+'」。'
    line+='请自己核实，若不适用就忽略。选取有助于学生的第一步，不要照搬备课稿或给出最终答案。'
    return [*prev[:-1],dict(role='user',content=prev[-1]['content'][:-len(ENDING)]+line+'\n'+ENDING)]

def panel(readout):
    v=read(use(readout,'verified.json'))
    assert v['trial' if 'trial' in v else 'seed']==42 and v['mode']=='public_read' and v['passed']
    p,r,s,d=ship.verify(v['folder'])
    generated=rows(r/'samples.jsonl')
    refs={x['q']:x for x in rows(use('roles02','samples.jsonl'))}
    tok=Tokenizer.from_file(str(TOK))
    source=originals()
    h=rows(use('panel01','ext.jsonl'))
    eligible=sorted([z for z in h if z['i']<0 and z['partition']=='dev'],key=lambda z:z['u'])
    assert len(eligible)==29 and len({t['q'] for t in eligible})==15
    arms=['original','role','draft','base',*v['arms']]
    bykey={};mapping=[]
    for x in eligible:
        q=x['q'];u=x['u'];i=x['i']
        prev,old=source[u];role=refs[q]['role']
        raw={a['arm']:a for a in generated if a['i']==i and a['role_id']==0}
        assert i==-u and all(a['q']==q for a in raw.values())
        assert q in prev['public'][-1]['content']
        for k in arms:
            clause=None if k in ('original','role') else raw['base' if k=='draft' else k]['text']['draft' if k=='draft' else 'shared']
            chat=talk(prev['public'],None if k=='original' else role,clause)
            ids=prompt(tok,chat)
            assert len(ids)+192<32768
            slot=hashlib.sha256((str(u)+'|'+str(ids)).encode()).hexdigest()
            obj=dict(id=slot,prediction=prev['prediction'],public=chat,prompt=ids)
            assert bykey.setdefault(slot,obj)==obj
            mapping.append(dict(arm=k,i=i,u=u,q=q,cluster=x['cluster'],slot=slot,
                                plan=clause,role=role,length=len(ids)))
    tasks=sorted(bykey.values(),key=lambda x:hkey(x['id']))
    chosen=max(tasks,key=lambda x:len(x['prompt']))
    dummy=dict(chosen,id='__padding__')
    for x in tasks:x['kind']='reader'
    return tasks,mapping,arms,dummy

def hkey(key):
    return hashlib.sha256(('math_reader_1218'+key).encode()).digest()

def run(out,pre,readout,mode,ok=''):
    assert mode in ('reader_smoke','reader_full')
    tasks,mapping,arms,dummy=panel(readout)
    full=len(tasks)
    engine=isolate(out/'reader.tar')
    sources={'gpu.py':ship.sources()['gpu.py'],'tutor_gpu.py':DIR/'tutor_gpu.py','reader.tar':out/'reader.tar'}
    code={k:sha(v) for k,v in sources.items()}
    if mode=='reader_smoke':tasks=tasks[:3]
    else:
        gate=read(use(ok,'verified.json'))
        assert gate['mode']=='reader_smoke' and gate['passed'] and gate['readout']==readout and gate['code']==code
    lines(out/'groups.jsonl',mapping)
    response=PARENT/'generate/responses.jsonl'
    cfg=dict(mode=mode,readout=readout,code=code,engine=engine,dummy=dummy,arms=arms,full=full,
       adapter=START,cfg=sha(PARENT/'adapter/adapter_config.json'),old=sha(response),
       replay=[x for x,y in list(originals().values())[:4]],transfer=sha(ROOT/PLAN),batch=4,max_new_tokens=192)
    ship.run_payload(out,pre,cfg,tasks,sources,remote.PY+' -B -u tutor_gpu.py '+remote.MODEL,3300)
