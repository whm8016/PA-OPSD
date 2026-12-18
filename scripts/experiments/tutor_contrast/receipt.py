"""Resolve actual generation dimensions from pinned worker calls and returned counts."""
from .plan import *
import ast
def run(o):
    o.mkdir();b=o.parent
    out={}
    for stage in ['probe01','trial02']:
        d=b/stage;f=d/'result';raw=d/'worker.py'
        assert digest(raw)==read(f/'done.json')['worker']==read(b/('audit_'+stage)/'passed.json')['worker']
        calls=[x for x in ast.walk(ast.parse(raw.read_text(encoding='utf8'))) if isinstance(x,ast.Call) and ast.unparse(x.func)=='e.infer']
        assert len(calls)==2
        k=0 if stage=='probe01' else 1
        opts={v.arg:ast.literal_eval(v.value) for v in calls[k].keywords}
        arms=['original'] if not k else ['plain','general','single','pair','flip','swap']
        log=(d/'run.log').read_text(encoding='utf8').splitlines()
        for a in arms:
            yr=rows(f/(a+'.jsonl'));n=opts['bs']
            assert len(yr)==n and all(len(x['tokens'])<=opts['limit'] for x in yr)
            assert len([x for x in log if x.startswith(f'{a} {n} {n} ')])==1
            out[a]=dict(batch=n,max_tokens=opts['limit'],worker=digest(raw),stage=stage)
        if not k:
            assert len(rows(f/'skills.jsonl'))==15 and any(x=='NOTES 15' for x in log)
            assert 'max_new_tokens=144' in raw.read_text(encoding='utf8')
            out['skills']=dict(batch=15,max_tokens=144,worker=digest(raw),stage=stage)
    assert [v['batch'] for v in out.values()]==[16,15]+[12]*6
    write(o/'effective.json',out)
    print('batch sizes',[v['batch'] for v in out.values()])
if __name__=='__main__':run(Path(sys.argv[1]))
