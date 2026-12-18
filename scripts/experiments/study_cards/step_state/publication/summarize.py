"""Descriptive checks on archived records only. Writes the supporting tables for the brief."""
from pathlib import Path
from collections import Counter
import json,hashlib
from ..io import read,use,rows,sha
from .. import ROOT
PROJECT=Path('docs/LongTutor_研究设计_20261218/个人状态与教学证据_20261218')
STEM='LongTutor_个人历史如何用于辅导'
def summary():
    stages=['clock01','diagnosis01']
    features=rows(use('clock01','samples.jsonl'))
    diag={e['index']:e for e in rows(use('diagnosis01','samples.jsonl'))}
    assert len(diag)==len(features)==700
    parts={'train':features[:420],'stage':features[420:560],'dev':features[560:],'held':features[420:]}
    result={}
    for label,seq in parts.items():
        result[label]={}
        for m in ['O','S']:
            nums=Counter();cases=[]
            for r in seq:
                d=diag[r['index']]
                assert r['q']==d['q'] and r['id']==d['id'] and r['support']==d['support']
                core=r['views'][m][1]
                n,acc,gap=core[0],core[6],core[3]
                fix=(acc>.8 and gap>4) or n==0 or acc<.5
                supported=r['support']>0
                personal=any(a!=0 for a in r['personal'])
                assert personal==supported and (not supported or r['coded'])
                pred=d['pred']
                if fix:
                    assert pred[m]==pred[m+'Q']==pred[m+'M']
                cases.append(dict(index=r['index'],q=r['q'],coded=r['coded'],support=r['support'],
                    individual=personal,fixed_by_rule=bool(fix),shared=pred[m+'Q'],richer=pred[m+'M']))
                nums.update(dict(n=1,coded=int(r['coded']),own=int(personal),fixed=int(fix),
                    own_fixed=int(personal and fix),own_free=int(personal and not fix),
                    changed=int(pred[m+'M']!=pred[m+'Q'])))
            result[label][m]=dict(nums)
            if label=='held':
                (PROJECT/('诊断逐题核对_'+m+'.jsonl')).write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in cases),encoding='utf8')
    assert result['held']['S']==dict(n=280,coded=48,own=43,fixed=94,own_fixed=10,own_free=33,changed=0)
    note='Counts from archived responses only. Fixed means the deterministic rule alone decides a label. The confidence tree can override more.'
    report=dict(explanation=note,values=result,sha={s:sha(use(s,'samples.jsonl')) for s in stages},
        router=sha(Path('scripts/experiments/study_cards/matrix_router.py')))
    (PROJECT/'当前题覆盖与改判.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return result
def diagrams():
    from . import figures as f
    out=PROJECT/'插图'
    out.mkdir(exist_ok=True,parents=True)
    log=[]
    for draw in [f.example,f.predict,f.retrieval,f.training]:
        for v in (True,False):
            log.append(draw(out,v))
    log=dict(checks=log,source=sha(Path(f.__file__)),images={v.name:sha(v) for v in out.iterdir() if v.suffix in ('.svg','.pdf','.png')})
    (PROJECT/'图表核验.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    PROJECT.mkdir(exist_ok=True,parents=True)
    print(summary()['held'],flush=True)
    diagrams()
