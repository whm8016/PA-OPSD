from .compare import *
from ..harness.cross_scores import vector
def run(out):
    out.mkdir()
    folder=BASE/'audit_full01'
    raw=read(folder/'paired.jsonl')
    assert sha(folder/'paired.jsonl')==load(folder/'verified.json')['hashes']['paired.jsonl']
    for d in ['selection_full01','relevance_full01','clock_full01']:verify(BASE/d)
    refs=read(BASE/'selection_full01/paired.jsonl');sims=read(BASE/'relevance_full01/paired.jsonl')
    clocks=read(BASE/'clock_full01/checked.jsonl')
    scored=len(sys.argv)>2
    inputs=read(BASE/'full_panel01/dev.jsonl')
    if scored:
        src=BASE/sys.argv[2]
        assert load(src/'recheck.json')['mean_bounds_checked']==6
        scores=read(src/'paired.jsonl')
    items=[]
    for j,(x,t,y,c,p) in enumerate(zip(raw,refs,sims,clocks,inputs,strict=True)):
        assert x['id']==t['id']==y['id']==c['id']==p['id']
        cur,h,_=split(p)
        u=dict(n=j+1,cur=cur,q=t['q'],refs=t['refs'],behind=t['hard'],prediction=x['prediction'],history=h[H],
            available=y['possible'],answers=[])
        for a in ARMS:
            v=x[a];assert v['text']==c[a]['text']
            score=None
            if scored:
                assert scores[j]['id']==x['id']
                rawscore=vector(scores[j]['scores'][a])
                score=rawscore.tolist() if rawscore is not None else None
            u['answers'].append(dict(text=v['text'],num=v['first'],hit=v['hit'],matched=t[a]['matched'],linked=y[a]['linked'],
                wrong=v['wrong'],outside=v['outside'],conflict=v['conflict'],temporal=c[a]['stale'],eos=v['eos'],score=score))
        items.append(u)
    assert len(items)==140
    page=Path(__file__).with_name('full_view.html')
    payload=json.dumps(dict(items=items,scored=scored),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    result=out/'全文与证据.html'
    result.write_text(page.read_text('utf8').replace('/*DATA*/',payload),'utf8')
    save(out/'done.json',dict(scored=scored,entry=sha(Path(__file__)),template=sha(page),hashes={result.name:sha(result)}))
if __name__=='__main__':run(BASE/sys.argv[1])
