"""Make a self-contained, model-free client for handoff03. No student record or label in the export."""
import ast
from .common import *
from .events import bank,key
from .release_binding import ticket,LATEST,Binder
from .compose_live import MANIFEST,tag
from . import fresh
def extract(source,names):
    src=read(HERE/(source+'.py'))
    result={}
    for node in ast.parse(src).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:name=node.name
        elif isinstance(node,ast.Assign) and len(node.targets)==1 and getattr(node.targets[0],'id',None) in names:
            name=node.targets[0].id
        else:continue
        result[name]=ast.get_source_segment(src,node)
    assert set(result)==set(names)
    return '\n\n'.join(result[k] for k in names)+'\n'
def run(out,version):
    meta=load(pin(version,root=NEW));assert meta['release']==MANIFEST==fresh.DIGEST
    assert all(sha(HERE/(f+'.py'))==h for f,h in meta['code'].items())
    cards=rows(pin(meta['library'],'reviewed.jsonl',NEW))
    _,store=fresh.package()
    records={}
    for x in cards:
        q=x['q'];it=store.get_item(q)
        assert x['item']==ticket(it) and not q in records
        records[q]=dict(item=x['item'],wording=tag(bank()[q]['body']),image=bool(it['has_image']))
    assert len(records)==20
    exceptions=[z for z in rows(pin(meta['library'],'samples.jsonl',NEW)) if z['screen']!='keep']
    assert len(exceptions)==18 and {x['q'] for x in exceptions}=={'2822','2999'}
    assert sha(pin(meta['library'],'samples.jsonl',NEW))=='acdce8ce43c05a168dea815c6481f68f289a64258b3586513eed63f2300ee359'
    for x in exceptions:
        assert x['plan'][0]=='H' and store.get_item(x['q'])['math']['op']=='G'
        assert '从过去到现在、从现在到将来' in x['wording']
        records[x['q']].setdefault('age_steps',{})[x['plan']]=ticket(x['wording'])
    base=out/'delivery';package=base/'longtutor_planning'
    package.mkdir(parents=True)
    for x in ('release_binding','step_writer','step_arithmetic','compose_live'):
        shutil.copyfile(out/'code'/(x+'.py'),package/(x+'.py'))
    text(package/'__init__.py','from .compose_live import Harness,Request\n')
    # Include only the arithmetic operations and static phrase check, never experimental constants.
    text(package/'structure.py','import ast\n'+extract('structure',['FORM','arithmetic']))
    text(package/'binding.py','import re\n'+extract('binding',['fence']))
    write(package/'reviewed.json',records)
    for f in package.glob('*.py'):
        code=read(f);compile(code,str(f),'exec')
        assert all(k not in code for k in ('REFERENCE','predictions','vllm','OPENAI','torch','score.json','choices03'))
    text(base/'README.md',read(HERE/'使用接口.md'))
    hashes={str(p.relative_to(base).as_posix()):sha(p) for p in sorted(base.rglob('*')) if p.is_file()}
    write(base/'manifest.json',dict(release=MANIFEST,version=LATEST,items=len(records),files=hashes))
    dump(out/'samples.jsonl',[dict(q=k,**v) for k,v in records.items()])
    write(out/'verified.json',dict(source=version,sha=sha(base/'manifest.json'),items=len(records),files=hashes,
          release=MANIFEST,students=0,api=0,updates=0))
    print(len(records),'static items',len(hashes),'component files')
