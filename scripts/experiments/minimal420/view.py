"""Generate a portable local viewer with no remote dependencies."""
from . import *
import sys,difflib,html,base64
RISK=BASE/'history_retrieval420_20261222_r1/risk01/check01'

def diff(a,b):
    def part(name,i,j,k,l):
        text=html.escape(b[k:l])
        return text if name=='equal' else '<mark>'+text+'</mark>'
    return ''.join(part(*s) for s in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes())
def build(tag):
    folder=D/tag
    report=read(folder/'summary.json')
    config=read(folder/'audit.json')
    status=read(folder/'status.json')
    assert not status['preview'] or tag.startswith('preview')
    cases=list(rows(folder/'cases.jsonl'))
    flags=read(RISK/'counts.json')['high_ambiguous']
    risk={v['qid']:v for v in rows(RISK/'all_questions.jsonl') if v['qid'] in flags['ids']}
    for v in cases:
        v['diff']=diff(v['source'],v['v2'])
        v['risk']=[]
        for key,x in risk.items():
            for t,desc in [('current','当前题'),('past','卡内旧题')]:
                if v['i'] in x[t]:
                    v['risk'].append(desc+' '+key+' · '+' '.join(w for k,w in x['tags'].items() if k not in ['image','needs_image','glyph']))
    images={}
    for q,v in Q.items():
        images[q]=[]
        for key,h in sorted(v['image_sha256'].items()):
            p=Path('data/xes3g5m/official/XES3G5M/metadata/images')/(key+'.png')
            assert sha(p)==h
            images[q].append(dict(key=key,url='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()))
    data=dict(items=cases,audit=config,grades=report,preview=status['preview'],images=images)
    template=Path(__file__).with_name('view.html')
    page=template.read_text(encoding='utf8').replace('/*PAYLOAD*/',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    dest=folder/'逐条核查.html'
    with dest.open('x',encoding='utf8') as f:f.write(page)
    dump(folder/'view.json',dict(html=sha(dest),script=sha(Path(__file__)),template=sha(template),source=sha(folder/'cases.jsonl')))
if __name__=='__main__':build(sys.argv[1])
