from pathlib import Path
from collections import Counter
import ast
import pytest
import torch
from scripts.experiments.tutor_inheritance import policy as p
from scripts.experiments.tutor_inheritance.loss import weights
from scripts.experiments.tutor_inheritance.plan import run
from scripts.experiments.tutor_transfer.exposure import elements,exposed,hits

B=p.PREV.parent/'tutor_inheritance_20261216_r1'
archive=pytest.mark.skipif(not (B/'cpu01/summary.json').exists(),reason='not available without archived raw generations')
def test_choice_never_observes_final_group():
    def v(ok,loss,a=0):
        return dict(ok=ok,regress=loss,A=a,M=0,bad=4-ok,joint=ok//2)
    rank={'parent':v(2,0),'full':v(3,1),'other':v(2,0)}
    check={'parent':v(2,0),'full':v(3,0),'other':v(3,0,1)}
    r=p.decisions(['full','other'],rank,check)
    assert r['top']==['full'] and r['protect']==['other']
    assert r['top_gate']==['full'] and r['protect_guard']==['parent']
    rank['other']=v(3,1)
    assert p.decisions(['full','other'],rank,check)['top']==['full','other']
    assert p.decisions(['full','other'],rank,check)['protect']==['parent']

def test_weights():
    small=torch.tensor([[9.,1.,2.,1.]])
    big=small+1
    m=torch.tensor([[False,True,True,True]])
    assert torch.equal(weights(small,big,m,'delta'),m.float()/3)
    for arm in ['ce','first','delta','shift']:
        a=weights(small,small,m,arm)
        assert a[0,0]==0 and a.sum().item()==pytest.approx(1)
    assert torch.allclose(weights(small,small-1,m,'shift'),m.float()/3)

@archive
def test_split_and_oracle():
    cfg,d=p.load(B/'panel01','label')
    for scope,n in [('nine',1680),('strict',36)]:
        folds=list(p.splits(cfg,scope))
        assert len(folds)==len(set(folds))==n
        assert all(len(a)+len(b)+len(c)==len(set(a+b+c)) for a,b,c in folds)
        if scope=='strict':
            people=p.rows(p.PRE/'panel01/train.jsonl')
            for a,b,c in folds:
                groups=[[s for t in people if t['i'] in indices for s in elements(t)] for indices in
                    [cfg['source']]+[sum((cfg['members'][q] for q in g),[]) for g in (a,b,c)]]
                assert all(not any(hits(s,exposed(v)) for s in u) for u,v in p.combinations(groups,2))
    rows=[v for g in d.values() for v in g.values()]
    assert len(rows)==18
    arms=[a for a in cfg['checks'] if a!='parent']
    assert sum(v['full']=='ok' for v in rows)==7
    assert sum(any(v[a]=='ok' for a in arms) for v in rows)==8
    assert sum(len({v[a]=='ok' for a in arms})>1 for v in rows)==3
    assert sum(all('A' in v[a] for a in arms) for v in rows)==7
    head=p.read(B/'policy01/summary.json')['nine_base']['methods']
    assert head['oracle']['ok']==pytest.approx(8/18) and head['random']['ok']==pytest.approx(7/18)
    assert head['top']['ok']<head['full']['ok'] and head['top']['nom_gain']>0
    assert head['protect_guard']['ok']<head['full']['ok']

@archive
def test_transfer():
    r=p.read(B/'transfer01/summary.json')['dev']
    assert r['n']==62 and r['lost_by_all']==[122] and len(r['agree'])==48
    assert r['counts']['live']['joint']==r['counts']['once']['joint']==32
    assert len(r['paired']['once']['joint']['win'])==len(r['paired']['once']['joint']['loss'])==4

@archive
def test_inputs(tmp_path):
    a=p.read(B/'pairs01/config.json')
    assert a['labels']==276 and a['removed']==137
    assert len({v['q'] for v in p.rows(B/'pairs01/pairs.jsonl')})==6
    with pytest.raises(FileNotFoundError):run(tmp_path/'short01_in','short')
    r=p.read(B/'cpu01/summary.json')
    assert r['max_err']<1e-6 and not r['alt_grad'] and not r['real_model']
    for f in Path(p.__file__).parent.glob('*.py'):ast.parse(f.read_text('utf8'))

@archive
def test_untouched_rollouts():
    from lxml import html
    old={(r['i'],r['name']):r['text'] for r in p.rows(p.PREV/'impact02/labeled.jsonl')}
    doc=html.parse(str(B/'view01/逐人核对.html'),parser=html.HTMLParser(encoding='utf8'))
    emitted=doc.xpath('//article')
    cells=doc.xpath('//button')
    assert len(cells)==len(emitted)==180
    assert len(set(x.get('id') for x in emitted))==180
    for i,v in enumerate(p.rows(B/'panel01/scores.jsonl')):
        expected="show(%s,'%s')"%(v['i'],v['tag'])
        assert sum(btn.get('onclick')==expected for btn in cells)==1
        item=doc.xpath(f'//article[@id="r{v["i"]}{v["tag"]}"]/pre')[0].text_content()
        assert old[v['i'],v['tag']]==item

@archive
def test_independent_count():
    from fractions import Fraction
    c,d=p.load(B/'panel01','label')
    values={k:[] for k in ['top','protect_guard']}
    for fold in p.rows(B/'policy01/nine.jsonl'):
        def grade(stage,k):
            g=[d[q] for q in fold[stage]]
            vs=[v for pair in g for v in pair.values()]
            ok=sum(v[k]=='ok' for v in vs)
            both=sum(all(v[k]=='ok' for v in pair.values()) for pair in g)
            protect=all(v[k]=='ok' or v['parent']!='ok' for v in vs) and all(
                sum(s in v[k] for v in vs)<=sum(s in v['parent'] for v in vs) for s in ['A','M'])
            return both,ok,protect
        arms=[a for a in c['checks'] if a!='parent']
        nom={a:grade('nominate',a) for a in arms}
        best=max(x[1] for x in nom.values())
        choices=[a for a in arms if nom[a][1]==best]
        valid=[a for a in arms if nom[a][2]]
        shortlist=[a for a in valid if nom[a]==max(nom[t] for t in valid)] or ['parent']
        final=[]
        for a in shortlist:
            _,n,safe=grade('confirm',a)
            final.append(a if safe and n>=grade('confirm','parent')[1] else 'parent')
        for label,ls in [('top',choices),('protect_guard',final)]:
            assert Counter(ls)==fold['results'][label]['weights']
            values[label].append(Fraction(sum(grade('readonly',a)[1] for a in ls),6*len(ls)))
    for k,vals in values.items():
        assert len(vals)==1680 and float(sum(vals)/len(vals))==pytest.approx(p.read(B/'policy01/summary.json')['nine_base']['methods'][k]['ok'])
