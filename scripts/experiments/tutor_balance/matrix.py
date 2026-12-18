"""Offline, source-linked inspection of measured one-step changes."""
from ..tutor_repair.task import Path,rows,read,digest,write
from .source import elements
import sys,json

def run(o):
    b=o.parent
    scores=b/'score01'
    stats=read(scores/'summary.json')
    assert stats['sha']==digest(scores/'all.jsonl')
    vs=rows(scores/'all.jsonl')
    ts=rows(b/'panel01/fit.jsonl')
    assert len(ts)==8 and len(vs)==64
    people=[dict(i=t['i'],q=t['q'],k=t['kind'],texts=t['texts'],items=elements(t),why=t['review'][1]['reason']) for t in ts]
    bundle=json.dumps(dict(people=people,vs=vs,stats=stats['cross']),ensure_ascii=False).replace('<',r'\u003c')
    o.mkdir()
    html=Path(__file__).with_name('matrix.html').read_text('utf8').replace('/*DATA*/',bundle)
    (o/'跨题影响.html').write_text(html,'utf8')
    write(o/'done.json',dict(files=digest(o/'跨题影响.html'),findings=stats['sha'],n=len(vs)))
if __name__=='__main__':run(Path(sys.argv[1]))
