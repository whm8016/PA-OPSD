"""Final offline cross-check against raw records and actual greedy tokens."""
from .source import *
from collections import Counter
from ..tutor_admit.assess import p_exact
def verify(o):
    b=o.parent;o.mkdir()
    for stage,f in [('replay01','read'),('probe01','prob'),('gpu01','drafts')]:
        d=b/stage
        assert digest(d/(f+'.jsonl'))==read(d/'done.json')['sha']
        assert read(d/'done.json')['steps']==0
    z=rows(b/'replay01/read.jsonl')
    assert len(z)==48 and len({(t['j'],t['position']) for t in z})==48 and all(t['exact'] for t in z)
    d=rows(b/'gpu01/drafts.jsonl')
    notes=rows(b/'verify01/notes.jsonl')
    assert all('当时你' not in x['note'] and '你当时' not in x['note'] for x in notes)
    for j,y in enumerate(d):
        a,c=z[2*j:2*j+2]
        assert a['j']==c['j']==j and a['i']==c['i']==y['i']
        assert a['actual']+c['actual']==y['content'].split('。')[1][:3]
        assert '你做对了。' in y['content']
        add(o/'quotes.jsonl',dict(i=y['i'],arm=notes[j]['arm'],note=notes[j]['note'],quote=y['content'].split('。')[1],raw=a['raw'],actual=a['actual']))
    swaps=Counter(t['raw']+'→'+t['actual'] for t in z if t['position']==0)
    x=rows(b/'report01/all.jsonl')
    assert len(x)==24 and all(a['i']==c['i'] and a['name']=='off' and c['name']=='on' for a,c in zip(x[:12],x[12:]))
    dif=[int(a['math'])-int(c['math']) for a,c in zip(x[:12],x[12:])]
    for a in x:
        assert a['text'] in (b/'view01/原稿.html').read_text('utf8') or __import__('html').escape(a['text']) in (b/'view01/原稿.html').read_text('utf8')
    assert sum(t['linked'] for t in x)==0 and not read(b/'report01/result.json')['passed']
    result=dict(switches=dict(swaps),math_better=dif.count(1),math_worse=dif.count(-1),p=p_exact(dif),expert='Codex',decision='reject',
                code={f.name:digest(f) for f in Path(__file__).parent.glob('*.py')})
    write(o/'verified.json',result);print(swaps,result['p'])
if __name__=='__main__':verify(Path(sys.argv[1]))
