from .apply import *
def parts(e):
    text=e.split('知识点:')[0].split('\n',1)[1]
    return [s.strip() for s in re.split('[，。；？！、：\n]',text) if 4<=len(s.strip())<=80]
def catalogue(t):
    es=elements(t);cur=parts(es[0])
    past=[dict(old=q(e),text=z) for e in es[1:] for z in parts(e)]
    assert past and cur and {e['old'] for e in past}==facts(t)[1]|facts(t)[2]
    return dict(旧片段=[dict(a=i,**z) for i,z in enumerate(past,1)],今片段=[dict(b=i,text=z) for i,z in enumerate(cur,1)])
SYS2=SYSTEM.split('先选一条')[0]+"""根据完整题面，找到一条适合迁移的旧题。从旧片段列表挑选一处旧题条件，返回其序号a，再从今片段挑一处当前题条件，返回序号b。这两个编号都是列表内的整数序号，不是题号。指出可迁移的一个具体关系或容易混淆的差别，并建议学生现在可执行的第一步，不解出最终答案。若有教研经验请应用。禁止虚构学生的做法。只返回JSON对象
{"a":旧片段序号整数,"b":今片段序号整数,"bridge":"两题联系或差异","next":"本题第一步"}
bridge和next各四到八十字符。"""
def indexed(b):
    cases={t['i']:t for t in panel()}
    result=tasks(b)
    for j in result:
        d=json.loads(j['messages'][1]['content']);j['messages'][0]['content']=SYS2
        d.update(catalogue(cases[j['i']]))
        j['messages'][1]['content']=json.dumps(d,ensure_ascii=False)
    return result
def unpack(y,j):
    d=json.loads(j['messages'][1]['content'])
    for k,l in [('a','旧片段'),('b','今片段')]:
        assert type(y[k])==int and 1<=y[k]<=len(d[l])
    a=d['旧片段'][y['a']-1];c=d['今片段'][y['b']-1]
    z=dict(old=a['old'],past=a['text'],now=c['text'],bridge=y['bridge'],next=y['next'])
    checkplan(z,j);return z
def run(o):
    assert (o.parent/'片段编号.md').is_file()
    batch(o,indexed(o.parent),unpack,3000,workers=2)
if __name__=='__main__':main(run)
