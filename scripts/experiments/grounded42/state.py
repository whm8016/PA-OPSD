"""Only training-time facts. Rebuild raw event chronology and cross-check the 12/20 replay."""
from collections import Counter,defaultdict
from . import R,J,read,rows,lines,dump,sha,inputs,fixture,qid,header,card
from .targets import extend,freeze
from ..education21 import records as rec
from ..dk_joint42.state import state
from ..dk_teacher128.evidence import raw

def facts(vals):
    return [sum(v['y'] for v in vals),len(vals)]

def show(v):
    return f'{v[0]}/{v[1]}'

def one(p,x,earlier):
    now=p['cur']; allh=p['h']
    assert x['id']==p['sample_id']==earlier['sample_id'] and qid(x)==now['q']
    assert all(e['t']<now['t'] for e in allh)
    batches=list(rec.first(allh))
    assert len(batches)>=3
    first=[z for g in batches for z in g]
    aligned=[z for z in first if z['cluster']!=now['cluster']]
    dates=sorted({u['t'] for u in aligned})
    assert len(dates)>=3
    def brief(vals):
        return f"{len(vals)}次中答对{sum(z['y'] for z in vals)}次"
    assert brief(first) in earlier['teacher_text']
    assert '、'.join(brief(g) for g in batches[-3:]) in earlier['teacher_text']
    assert len(set(z['j'] for z in aligned))==len(aligned)
    windows=[facts([u for u in aligned if u['t']==t]) for t in dates[-3:]]
    tie=[u for u in aligned if set(u['leaves'])&set(now['leaves'])]
    matched=[u for u in tie if u['kind']==now['kind']]
    similar=[u for u in aligned if now['math'] and u['math'] and now['math']['op']==u['math']['op']
             and now['math']['condition']==u['math']['condition'] and now['math']['goal_key']==u['math']['goal_key']]
    text='学生记录（只供备课，答对次数/总次数）\n每类相似题面只取最早一批，排除本题同类题面。全部'+show(facts(aligned))
    text+='，最近三个作答时刻从早到晚依次为'+'、'.join(map(show,windows))+'。'
    text+=('同一细知识点'+show(facts(tie))+'。' if tie else '未见相同细知识点的记录。')
    if similar:text+='有标注且关系、条件和所求同类的题为'+show(facts(similar))+'。'
    text+='只据此调节提示详略。证据少或表现不一时把问题拆小。别复述数字，也别推断用过的步骤或错因。'
    return dict(id=p['sample_id'],q=now['q'],cutoff=now['t'],total_strict=len(allh),first=facts(first),eligible=facts(aligned),
        first_excluded=[u['j'] for u in first if u['cluster']==now['cluster']],positions=[u['j'] for u in aligned],
        dates=dates[-3:],recent=windows,leaf=facts(tie),same_leaf_kind=facts(matched),same_math=facts(similar),
        same_math_j=[u['j'] for u in similar],same_leaf_j=[u['j'] for u in tie],math_coded=bool(now['math']),text=text)

def main():
    d=rec.OUT/'audit01'
    prior=d/'teacher_batches.jsonl'
    assert sha(prior)==read(d/'verified.json')['batch_cards']=='cd07173367f225e1552d1926298898e5d573dc804b59974a1d23aa6b54eef543'
    people=rec.inputs()
    train=fixture('math')
    assert len(people)==len(train)==128
    facts_by_id={x['sample_id']:x for x in rows(prior)}
    docs=[one(p,x,facts_by_id[x['id']]) for p,x in zip(people,train,strict=True)]
    legacy=raw/'sft_legacy.jsonl'
    assert sha(legacy)==read(J/'state01/summary.json')['source']['train']
    index={x['sample_id']:x for x in rows(legacy)}
    for i,(x,v,pr) in enumerate(zip(train,docs,rows(J/'state01/train.jsonl'),strict=True),1):
        assert state(x,index[x['id']],i,True)==pr and pr['strict']==v['total_strict']
    assert sum(v['total_strict'] for v in docs)==25329
    assert sum(v['first'][1] for v in docs)==23005
    p=R/'targets/stats.jsonl'
    if not p.exists():lines(p,docs)
    assert rows(p)==docs
    new=[extend(x,v['text']) for x,v in zip(train,docs)]
    a,b,dev=inputs()
    table={x['question_id']:x['cluster'] for x in rows(rec.TABLE)}
    train_cl={table[qid(x)] for x in b}
    dev_cl={table[qid(x)] for x in dev}
    overlap=[i for i,x in enumerate(dev,1) if table[qid(x)] in train_cl]
    assert overlap==[93,124]
    cluster_pairs=[dict(dev_index=i,dev_id=x['id'],q=qid(x),cluster=table[qid(x)],
                      fit=[dict(fit_index=j,fit_id=y['id'],q=qid(y)) for j,y in enumerate(b,1)
                           if table[qid(y)]==table[qid(x)]]) for i,x in enumerate(dev,1) if i in overlap]
    assert all(v['q']=='779' and [r['q'] for r in v['fit']]==['4136','4136'] for v in cluster_pairs)
    assert all([r['fit_index'] for r in v['fit']]==[71,83] for v in cluster_pairs)
    link=R/'targets/overlap.json'
    if not link.exists():dump(link,cluster_pairs)
    assert read(link)==cluster_pairs
    freeze('state',new,dict(source=sha(prior),raw=sha(legacy),changed=128,same_ce=128,proof=sha(p),
        parent=sha(R/'targets/math.jsonl'),strict=25329,contemporaneous=143,first=23005,
        retained=sum(v['eligible'][1] for v in docs),excluded_people=[i for i,v in enumerate(docs,1) if v['first_excluded']],
        overlap_dev=overlap,overlap=sha(link),fit_templates=len(train_cl),dev_templates=len(dev_cl),
        leaf_available=sum(v['leaf'][1]>0 for v in docs),leaf_three=sum(v['leaf'][1]>=3 for v in docs),
        math_coded=sum(v['math_coded'] for v in docs),math_available=sum(v['same_math'][1]>0 for v in docs),
        math_three=sum(v['same_math'][1]>=3 for v in docs)))

if __name__=='__main__':main()
