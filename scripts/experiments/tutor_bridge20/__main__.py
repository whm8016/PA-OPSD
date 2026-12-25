"""No training or inference. Only join two signed archives after blind review."""
import sys
from . import R, P, W, PLAN, CONTRASTS, Path, re, read, sha, rows, dump, lines, make, table

def report(tag,reading):
    score=W/reading
    pv=read(P/'verified.json')
    wv=read(W/'verified.json')
    mark=read(score/'verified.json')
    assert wv['ok'] and mark['ok'] and mark['inputs']==sha(W/'verified.json')
    assert wv['n']==37 and not wv['smoke'] and not pv['smoke']
    assert pv['steps']==pv['api']==wv['steps']==wv['api']==0
    assert sha(P/'rows.jsonl')==pv['data'] and sha(P/'panel.jsonl')==pv['panel']
    assert sha(P/'summary.json')==pv['summary'] and sha(W/'cases.jsonl')==wv['cases']
    assert all(sha(score/k)==v for k,v in mark['files'].items())
    out=R/tag
    out.mkdir()
    pins=[P/'verified.json', W/'verified.json', score/'verified.json', PLAN,Path(__file__),Path(__file__).with_name('__init__.py')]
    dump(out/'input.json',{str(q):sha(q) for q in pins})
    try:
        joined=make(rows(P/'panel.jsonl'),rows(W/'cases.jsonl'),rows(P/'rows.jsonl'),rows(score/'by_arm.jsonl'))
        stats=table(joined)
        metrics=read(score/'metrics.json')
        changes=read(P/'summary.json')['groups']['wrong']['contrasts']['clue-generic']
        for key,(left,right,n) in CONTRASTS.items():
            block=metrics[key]
            for winner,who in [('first',left),('second',right)]:
                assert sum(c[winner]+c['both'] for c in stats[key].values())==block['by_arm'][who]['strict']
        for k,field in [('lower','down'),('higher','up'),('flat','flat')]:
            assert sum(stats['main'][k].values())==changes[field]
        lines(out/'pairs.jsonl',joined)
        dump(out/'summary.json',stats)
        text=['# 教师少支持一个错词，整段就能重写好吗','',
              '[对照约定](../同稿概率与改对.md) · [原稿概率](../../tutor_critic20_20261220_r1/pressure01/summary.json) · [重写判定](../../tutor_rewrite20_20261220_r1/rewrite01/'+reading+'/by_arm.jsonl) · [按训练行号对齐](pairs.jsonl)','',
              '左侧是把原稿喂到错误位置时，第一种提示相对第二种提示，照写那个错误片段的概率变化。右侧是在同一人、同一份稿上从更早的切口分别重写后，是否严格改对。严格改对要求解决原错、能推进，没有新错、直答、回避或缺漏。','',
              '|第一种提示与第二种提示|原错概率|人数|仅第一种改对|仅第二种改对|都改对|都没改对|','|---|---|---:|---:|---:|---:|---:|']
        names={'main':'理由与通用，37 人','clean':'理由与通用，去终值 18 人','both':'外部与自审，均可用 28 人'}
        for key,name in names.items():
            for k,word in [('lower','降'),('higher','升'),('flat','持平')]:
                v=stats[key][k]
                text.append(f"|{name}|{word}|{sum(v.values())}|"+'|'.join(map(str,v.values()))+'|')
        text+=['','后两组都是 37 人的子集。两次比较给模型的全部消息并不完全相同。旧稿位置的概率来自有联合备课的教师，新后缀则从公开卡、留存段和该条意见开始写。新稿可以绕开旧位置。表格只能说明两种现象是否同时出现，不能把改对归因于那一个词。没有更新模型或测部署首答。']
        (out/'概率与重写.md').write_text('\n'.join(text)+'\n','utf8')
        (out/'run.log').write_text('Verified one record per preselected case and group, direction and blinded rewrite margins.','utf8')
        dump(out/'verified.json',dict(n=37,api=0,gpu=0,steps=0,files={p.name:sha(p) for p in out.iterdir()}))
        print(stats['main'])
    except Exception as e:
        dump(out/'failed.json',dict(cause=repr(e)))
        raise

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3 and all(re.fullmatch('[a-z0-9_]+',t) for t in sys.argv[1:])
    report(*sys.argv[1:])
