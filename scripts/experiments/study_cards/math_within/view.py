from .exact import BASE,Path,sys,sha,json,read,load,verified
def run(out):
    src={stage:verified(BASE/stage) for stage in ('pack01','score01','overlap01','rank01')}
    assert src['rank01']['source']==src['overlap01']['source']==sha(BASE/'score01/done.json')
    archive=BASE.parent/'time_binding_20261216_r1/full_panel01'
    assert sha(archive/'dev.jsonl')==load(archive/'manifest.json')['files']['dev.jsonl']
    dev=read(archive/'dev.jsonl')
    picked=set(load(BASE/'rank01/summary.json')['last']['selected'])
    pairs={x['q']:x for x in read(BASE/'score01/pairs.jsonl')}
    groups={}
    for t,s,o in zip(read(BASE/'pack01/drafts.jsonl'),read(BASE/'rank01/rows.jsonl'),read(BASE/'overlap01/labels.jsonl'),strict=True):
        q=s['q'];i=s['number'];d=dev[i-1]
        assert t['label']==s['label']==o['label'] and t['digest']==s['digest'] and s['id']==d['id']
        msg=d['public'][1]['content']
        card=json.loads(msg.split('学情记录\n')[1].split('\n预测诊断')[0])
        hist=[x for x in card['可引用历史'] if x.split(']')[0][1:] in s['refs']]
        assert hist
        if q not in groups:
            delta=''
            if q in pairs:
                a,b=[float(row[4]) for row in pairs[q]['diff']]
                delta=f'{a:+.3f}' if a==b else f'{a:+.3f} 至 {b:+.3f}'
            groups[q]=dict(q=q,number=i,question=t['question'],refs=s['refs'],history=hist,pair=q in pairs,delta=delta,items=[])
        assert groups[q]['number']==i and groups[q]['refs']==s['refs']
        v=s['score']
        if v:
            v=[v[k+'_score'] for k in ['history','strategy','coherence','comprehension','overall']]
            v.insert(4,sum(v[:4])/4)
        groups[q]['items'].append(dict(label=s['label'],text=t['text'],v=v,n=s['n'],last=s['last'],pick=s['label'] in picked,
            sources=s['sources'],note=s['note'],code=s['code'],seen=bool(o['previous'])))
    assert len(groups)==38 and len(pairs)==9 and len(picked)==38
    out.mkdir()
    html=Path(__file__).with_name('cases.html')
    body=html.read_text('utf8').replace('=DATA;','='+json.dumps(list(groups.values()),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')+';')
    file=out/'固定引用看数学步骤.html'
    file.write_text(body,'utf8')
    (out/'done.json').write_text(json.dumps(dict(code=sha(Path(__file__)),template=sha(html),api=0,
        source={k:sha(BASE/k/'done.json') for k in src},hashes={file.name:sha(file)}),indent=2),'utf8')
    print(len(groups),len(picked))
if __name__=='__main__':run(BASE/sys.argv[1])
