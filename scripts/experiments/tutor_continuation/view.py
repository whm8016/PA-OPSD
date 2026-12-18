"""Self-contained reading copy. Show exact student-facing text next to its evidence."""
import json,sys
from pathlib import Path
from ..tutor_repair.task import read,rows,write,split,H,q,digest
from .blind import collect
def run(o):
    o.mkdir()
    b=o.parent
    people=[]
    for panel in ['confirm','dev']:
        scored={(v['i'],v['arm']):v for v in rows(b/('score_'+panel)/'items.jsonl')}
        students={}
        for label,t,r in collect(b,panel):
            i=t['i']
            u=students.setdefault(i,dict(i=i,set=panel,task=split(t)[0],history=split(t)[1][H],arms={}))
            v=scored[i,label]
            u['arms'][label]=dict(text=r['content'],code=v['code'],joint=v['joint'],note=v['note'],special=v['substantive'])
        people.extend(students.values())
    assert len(people)==80
    text=Path(__file__).with_name('view.html').read_text(encoding='utf8')
    dest=o/'逐人核对.html'
    dest.write_text(text.replace('__JSON__',json.dumps(people,ensure_ascii=False).replace('<',r'\u003c')),encoding='utf8')
    assert json.loads(dest.read_text(encoding='utf8').split('id="data">')[1].split('</script>')[0])==people
    write(o/'config.json',dict(sha=digest(dest),people=len(people),n=sum(len(t['arms']) for t in people)))
if __name__=='__main__':run(Path(sys.argv[1]))
