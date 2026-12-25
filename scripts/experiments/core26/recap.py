"""Resume pinned LongTutor scoring on archived Content rows, with every provider disabled.

Input is the actual first reply and its already verified five Content fields, never
memory or diagnostic completions. Only content.scored and complete avg_scores
are meaningful. No incomplete mean, Memory, Diagnosis, or ROUGE is exported.
"""
from pathlib import Path
import io,contextlib,json,sys
from unittest.mock import patch
from . import R,sha,read,rows,lines,dump,hidden
from .plan import verify,SPECS
from ..opd_evolution_research import content_deck as deck

def resume(root,sc,refs,arm,jobs,board):
    dest=root/arm;dest.mkdir()
    raw=dest/'pred.jsonl';out=dest/'cached_content.jsonl'
    values=[];pred=[]
    assert len(board)==len(jobs)==len(refs)==140 and len({r['id'] for r in board})==140
    for j,c,r in zip(jobs,board,refs,strict=True):
        assert j['id']==c['id']==r['_key'] and j['key']==c['key']
        assert j['gold']==sc._norm_text(r['content'])
        assert deck.bind(sc,j['pred'],j['gold'])==c['key']
        if c['scores'] is not None:
            record=c['record']
            assert sha(record['source'])==record['sha'] and c['scores']==record['scores']
        values.append(dict(_key=c['id'],content_scores=c['scores']))
        pred.append(dict(_key=j['id'],content=j['pred']))
    lines(raw,pred);lines(out,values);before=sha(out)
    args=['--pred',str(raw),'--gold',str(deck.ARCH/'gold.jsonl'),'--out',str(out),
       '--model',deck.MODEL,'--temperature','0','--max_tokens','2500','--max_retries','1',
       '--resume','True','--workers','1','--limit','140']
    with contextlib.redirect_stdout(io.StringIO()) as log,contextlib.redirect_stderr(io.StringIO()),\
         patch.object(sc,'chat_completion_with_retry',side_effect=AssertionError('offline resume')) as guard:
        status=sc.main(args)
    rendered=log.getvalue()
    assert status==0 and guard.call_count==0 and before==sha(out)
    cont=json.loads(rendered[rendered.index('{\n  "pred"'):])
    assert cont['already_done']==cont['samples']==140 and cont['new']==cont['missing_gold']==0
    used=cont['content']['scored']
    return dict(n=140,scored=used,avg_scores=cont['content']['avg_scores'] if used==140 else None,
           predictions=sha(raw),records=before,command=args,new=0,api=0)

def run(mode,tag,dry,gname=None):
    hidden();design=verify()
    assert 'revision' in design and mode in ('check','finish')
    d=R/dry;v=read(d/'verified.json')
    assert all(sha(d/k)==h for k,h in v['manifest'].items()) and v['plan']==sha(R/'plan.json')
    sc,refs=deck.source()
    if mode=='check':
        assert not gname and v['n']==280
        arms=('raw','b0');matches=read(d/'reuse.json')
    else:
        g=R/gname;a=read(g/'verified.json')
        assert v['n']==1120 and a['inputs']==sha(d/'verified.json')
        assert all(sha(g/k)==h for k,h in a['files'].items())
        assert sha(g/'verified.json')==read(R/'account01/verified.json')['scoring']
        arms=SPECS;summary=read(g/'summary.json')
    stats={};dest=R/tag;dest.mkdir()
    for k in arms:
        jobs=rows(d/(k+'.jsonl'))
        if mode=='check':
            board=[]
            for j in jobs:
                match=matches.get(j['slot'],{})
                board.append(dict(id=j['id'],key=j['key'],scores=match.get('scores'),record=match))
        else:
            board=rows(g/(k+'.jsonl'))
        u=resume(dest,sc,refs,k,jobs,board)
        if mode=='finish':
            w=summary[k]['all']
            assert u['scored']==w['ok']
            if w['ok']==140:
                assert u['avg_scores']=={m:round(n,1) for m,n in w['dimensions'].items()}
        else:
            assert u['scored']==v['archived'][k] and u['avg_scores'] is None
        stats[k]=u
    dump(dest/'verified.json',dict(scope='Content only. Omit missing fields, partial averages and all other tasks.',
        inputs=sha(d/'verified.json'),records=sha(g/'verified.json') if gname else None,
        api=0,mode=mode,upstream=deck.UPSTREAM,script=sha(__file__),grader=sha(sc.__file__),
        version=deck.MODEL,groups=stats))
    print('official Content-only resume, no model',[(k,u['scored']) for k,u in stats.items()])
if __name__=='__main__':run(*sys.argv[1:])
