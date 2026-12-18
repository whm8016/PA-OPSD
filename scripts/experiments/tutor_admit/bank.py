from .probe import *
from functools import lru_cache
@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(TOK))
from .assess import SYSTEM,validate
from .dk import batch,main
from ..tutor_repair.task import REF as refs
SYS="""请给小学数学导师提供一份可直接用于训练的中文示范。输入是同一个学生的公开记录，按给定教学策略写给学生。内部先算对并核实旧题，不能在输出透出最终答案、待选公式或学生没有展示过的步骤。只返回JSON对象，必含以下字符串。
history：引用一条有帮助的旧题，用英文方括号题号标明，明确学生当时做对了或做错了，简明说一个旧题题面可核实的数学条件。记录没有学生的解题过程，禁止断言或猜测当时用了什么方法、怎么出错或掌握什么。不要用“你当时是先……”一类预设性问题。不得换人。约二十到五十字，以中文句号结尾。
hint：自然承接上一句，引导学生做当前题的一小步。最好点明两题条件的对应或不同，但没有真实联系就明确区分，不硬套。只给一条数学上有用、能动笔的提示，末尾提出一个有针对性的小问题。不能直接说出所求的任何一空、答案选项或题目要求选择的公式。不写题号，约三十到八十字。不要输出分析、标题或序号。"""
def pool():
    ts=rows(PRE/'panel01/train.jsonl');ds=rows(PRE/'panel01/dev.jsonl')
    deny=select()[0]+cohort();old=exposed([elements(x)[0] for x in ds])
    assert len(ts)==420 and len(ds)==140
    assert not {t['id'].split('||')[0] for t in ts}&{t['id'].split('||')[0] for t in ds}
    keep=[t for t in ts if not any('image_' in x or hits(x,old) for x in elements(t)) and any(facts(t)[1:]) and t['i'] not in {r['i'] for r in deny} and facts(t)[0] not in {q(x) for x in elements(t)[1:]}]
    assert len(keep)==79
    return keep
SYS+='\nhistory中必须逐字包含“做对了”或“做错了”之一，且只引用一道题。'
def valid(v,j):
    a=v['history'];h=v['hint']
    assert isinstance(a,str) and isinstance(h,str) and a.endswith('。') and 8<len(a)<=95 and 9<len(h)<=135
    assert len(refs.findall(a))==1 and not refs.findall(h) and '<|' not in a+h
    oid,=refs.findall(a)
    assert oid in j['allowed']
    assert ('做对' if oid in j['right'] else '做错') in a
    assert not ('做对' in a and '做错' in a)
    assert len(tokenizer().encode(a+h,add_special_tokens=False).ids)<192
def make(t):
    return dict(k=t['i'],allowed=sorted(facts(t)[1]|facts(t)[2]),right=sorted(facts(t)[1]),messages=[
        dict(role='system',content=SYS),dict(role='user',content=t['public'][1]['content'])])
def run(o,op,*args):
    ts=pool()
    if op in ['pilot','rest']:
        subset=ts[:3] if op=='pilot' else ts[3:]
        if op=='rest':assert not read(o.parent/args[0]/'done.json')['failed']
        return batch(o,[make(t) for t in subset],valid,3300,3)
    sources=[o.parent/k for k in args]
    examples={}
    for src in sources:
        assert digest(src/'answers.jsonl')==read(src/'done.json')['sha']
        jobs={v['k']:v for v in rows(src/'jobs.jsonl')}
        for x in rows(src/'answers.jsonl'):
            t,=[t for t in ts if t['i']==x['k']]
            assert jobs[t['i']]==make(t) and t['i'] not in examples
            examples[t['i']]=x
    assert len(examples)==len(ts)
    if op=='review':
        jobs=[]
        for t in ts:
            x=examples[t['i']]
            if not x['ok']:continue
            v=x['value'];u=elements(t)
            item=dict(当前题=u[0],可见历史=u[1:],导师原文=v['history']+v['hint'])
            jobs.append(dict(k=t['i'],allowed=sorted(facts(t)[1]|facts(t)[2]),messages=[
                dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(item,ensure_ascii=False))]))
        random.Random(121706).shuffle(jobs)
        return batch(o,jobs,validate,budget=3000,workers=3)
    raise ValueError(op)
if __name__=='__main__':main(run)
