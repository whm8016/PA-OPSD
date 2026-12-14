"""Frozen 7B control: explicitly ask to quote the source, without naming it."""
from cf_choice import *
def run_control(name):
    m,tok,rev=init()
    path=Path('evaluation.json')
    assert data.digest(path)==DEV
    sysmsg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    rows=[]
    for z in data.read_json(path):
        s,u=public(z,sysmsg)
        before='第一句用“还记得”唤起答对旧题中的具体数量或条件。'
        after='第一句必须用下面的格式，原文摘录所选旧题中含具体数字的关键片段，不能提另一道题。格式为：还记得“……”那道题吗？'
        assert u['content'].count(before)==1
        chat=[s,dict(u,content=u['content'].replace(before,after))]
        rows.append(dict(id=z['id'],chat=chat,p=ids(tok,chat)))
    out=Path(name)
    out.mkdir()
    data.write_json(out/'config.json',dict(base=rev,dev=DEV,source=data.digest(Path(__file__)),entry=data.digest(Path('cf_choice.py')),before=before,after=after))
    evaluate(rows[:16],out/'pilot.jsonl',tok,m)
    evaluate(rows,out/'readout.jsonl',tok,m)
    assert list(data.read_jsonl(out/'pilot.jsonl'))==list(data.read_jsonl(out/'readout.jsonl'))[:16]
if __name__=='__main__':
    import sys
    run_control(sys.argv[1])
