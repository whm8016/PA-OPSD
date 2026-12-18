"""Render two-student real log odds without showing reference content or pupil IDs."""
from pathlib import Path
from .profiles import one
from ..tutor_repair.task import read,rows,split,q,H
import json,sys

def render(o,dest,stage):
    pool='admit' if stage.startswith('confirm') else 'dev'
    weights=['confirm'] if pool=='admit' else ['start','live','fixed','ce','random']
    cards=rows(o/'cross01'/(pool+'.jsonl'))
    table=[]
    for j,card in enumerate(cards):
        cur=q(split(card['cases'][0])[0])
        ids=sorted(q(t) for t in split(card['cases'][0])[1][H])
        table.append(dict(i=j+1,q=cur,ids=ids,model={}))
    for weight in weights:
        z=[rows(o/stage/'result'/(weight+str(i)+'.jsonl')) for i in (0,1)]
        for j,(p,t) in enumerate(zip(*z,strict=True)):
            assert p['key']==t['key']==cards[j]['key'] and p['signs']==t['signs']
            for direction in [p,t]:assert direction['cur']==table[j]['q']
            table[j]['y']=p['signs']
            table[j]['model'][weight]={kind:[[round(h*v,7) for h,v in zip(one(r,kind)['cell'],r['signs'])] for r in (p,t)] for kind in ['mean','total']}
    fit=read(o/('gpu_calibration01' if stage=='confirm01' else 'gpu_calibration02')/'summary.json')
    cut={k:[fit['confirm_'+k]['folds'][c['q']]['threshold'] if pool=='admit' else fit['confirm_'+k]['fit_all'] for c in table] for k in ['mean','total']}
    payload=json.dumps(dict(data=table,cuts=cut,admit=pool=='admit',names=weights))
    template=Path(__file__).with_name('calibration.html').read_text('utf8')
    if pool=='dev':template=template.replace('它能分出谁做对了，却可能两个人都夸','同一道旧题，换了学生能否改口？')
    with dest.open('x',encoding='utf8') as f:f.write(template.replace('/*PAYLOAD*/',payload))
if __name__=='__main__':render(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
