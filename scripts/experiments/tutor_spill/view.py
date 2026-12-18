"""Join first-fork replay and citation scores to the authenticated free generations."""
from pathlib import Path
import sys,json
from ..tutor_handoff.pack import rows,load,dump,write,digest,G
from ..tutor_repair.task import split,q,H,status
from ..tutor_replay.joint_eval import diverge
ROOT=Path('outputs/pa_opsd/tutor_spill_20261216_r1')
def run(out,prior):
    out.mkdir()
    old=ROOT.with_name('tutor_digit_20261216_r2')
    ks=['base','live','skip7','skip8']+([] if prior else ['cal','scale'])
    grants={}
    def seal(p):
        grants[str(p)]=digest(p)
        return p
    tr=ROOT/'first01'
    assert all(digest(tr/k)==v for k,v in load(seal(tr/'done.json'))['files'].items())
    a=load(tr/'rows.json')
    cases={e['j']:e for e in load(tr/'cases.json') if e['lost']}
    assert len(cases)==18
    panel=rows(seal(G.parent/'panel01/inputs/dev.jsonl'))
    gen={};rec={}
    for k in ks:
        src=old if k in ('skip7','skip8') or prior else ROOT
        p=src/'check_full'
        assert digest(src/'full/verified.json')==load(seal(p/'results.json'))['source']
        f=p/'generated'/(k+'.jsonl')
        assert digest(seal(f))==load(seal(p/'generated/done.json'))[f.stem]
        gen[k]=rows(f)
        assert len(gen[k])==140
        if k in ('live','base'):assert gen[k]==rows(old/'check_full/generated'/f.name)
        rec[k]=[x for x in rows(seal(p/'citations/records.jsonl')) if x['arm']==k]
    items=[]
    for j,(x,r) in enumerate(zip(panel,a,strict=True),1):
        assert j==r['j']
        cur,card,_=split(x)
        history=[dict(id=q(t),text=t,right=t.endswith('结果: 正确')) for t in card[H]]
        visible={h['id'] for h in history}
        group={}
        for k in ks:
            g=gen[k][j-1]
            ref=gen['base'][j-1]
            assert x['id']==g['id'] and ref['prompt']==g['prompt']
            meta=rec[k][j-1]
            assert meta['j']==j and meta['q']==q(cur)
            assert all(meta[key]==v for key,v in status(x,g['content']).items())
            assert meta['first_out']==bool(meta['first'] and meta['first'] not in visible)
            if k in ('live','cal','scale'):
                i=diverge(ref['tokens'],g['tokens'])
                assert [i,g['tokens'][i]]==r['first'][k]
            group[k]={key:meta[key] for key in ('first_out','hit','safe','silent','first','outside')}
            group[k].update(text=g['content'],n=len(g['tokens']))
        detail=r['details'].get('live',{})
        chosen=j in cases
        if chosen:assert detail['lost'] and group['live']['first_out'] and group['live']['first'].startswith(detail['target'])
        items.append(dict(j=j,q=q(cur),question=cur.split('知识点:')[0].strip(),records=history,versions=group,
                          selected=chosen,lost=detail.get('lost',False),fork=r['first']['live'][0]+1,
                          code=detail.get('code'),target=detail.get('target'),status=cases[j]['status'] if chosen else {}))
    stats={}
    for name,block in [('all',items),('lost',[x for x in items if x['lost']]),('seven',[x for x in items if x['selected']])]:
        stats[name]=dict(n=len(block),questions=len(set(x['q'] for x in block)),arms={k:{key:sum(x['versions'][k][key] for x in block) for key in ('first_out','hit','safe','silent','outside')} for k in ks})
    assert len(items)==140 and stats['seven']['n']==18
    write(out/'records.jsonl',items)
    dump(out/'totals.json',stats)
    page=seal(Path(__file__).with_name('viewer.html')).read_text(encoding='utf8')
    target=out/'题号与教学原文.html'
    target.write_text(page.replace('__DATA__',json.dumps(items,ensure_ascii=False).replace('<',r'\u003c')),'utf8')
    dump(out/'done.json',dict(entry=digest(Path(__file__)),sources=grants,files={p.name:digest(p) for p in out.iterdir()}))
    print(stats['seven'])
if __name__=='__main__':
    assert sys.argv[2] in ['prior','full']
    run(ROOT/sys.argv[1],sys.argv[2]=='prior')
