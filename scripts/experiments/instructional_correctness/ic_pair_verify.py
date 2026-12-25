"""Separate read-back of row counts, request binding and review flags."""
import sys,csv,json
from pathlib import Path
from collections import Counter
from .prepare import sha,many,get,save,digest
from .ic_pair import V5
def verify(out,report):
    root=report.parent
    jobs={t['uid']:t for t in many(root/'prep01/jobs.jsonl')}
    answers={p.stem:get(p) for p in root.glob('call*/*.ok')}
    orig={(z['arm'],z['i']):z for z in many(V5/'analysis01/rows.jsonl')}
    data=many(report/'rows.jsonl');stats=get(report/'status.json')
    csvrows=list(csv.reader((report/'逐人核查.csv').open(encoding='utf-8-sig')))
    assert len(csvrows)==281 and all(len(row)==19 for row in csvrows)
    assert len(jobs)==426 and len(answers)==stats['valid']
    assert len(list(root.glob('call*/*.claim')))==stats['cost']['calls']
    checks=Counter();changed=[]
    for row,ref,tab in zip(data,many(root/'prep01/panel.jsonl'),csvrows[1:],strict=True):
        arm=row['arm'];i=row['i'];raw=orig[arm,i]
        assert row['id']==ref['id']==raw['id'] and tab[0]==arm and int(tab[1])==i and tab[-1]==raw['reply']==row['reply']
        bodies={}
        for k,u in ref['keys'].items():
            msg=jobs[u]['messages']
            assert digest(msg)==u and len(msg)==2
            bodies[k]=json.loads(msg[1]['content'])
            assert bodies[k]['MODEL']==raw['reply'] and bodies[k]['HISTORY']==raw['history']
            assert bodies[k]['QUESTION']=='当前题\n'+raw['current'].split('知识点:')[0].strip()
            if u in answers:assert answers[u]==row['detail'][k]
            else:assert row['status'][k]=='missing'
        assert bodies['old']==bodies['new'] and 'GOLD' not in bodies['history']
        if arm=='candidate':
            if raw['reply']!=orig['full',i]['reply'] or raw['history']!=orig['full',i]['history']:changed.append(i)
            continue
        if row['audit']['label']=='error':
            checks['errors']+=1
            for k in ('new','old'):
                low=row[k] in (1,2,3)
                checks[k]+=low
                checks[k+'_review']+=int(low or bool(tab[7]))
            checks['both_review']+=int(any(row[k] in (1,2,3) for k in ('new','old')) or bool(tab[7]))
        if raw['category']=='无依据':
            checks['history']+=1
            checks['caught']+=int(row['h']=='unsupported' or bool(tab[8]))
    assert changed==[53,70] and checks['history']==18 and checks['errors']==48
    for k in ('old','new'):
        assert checks[k]==stats['compare']['known'][k]['le3'] and checks[k+'_review']==len(stats['compare']['known'][k+'_review'])
    assert checks['caught']==stats['full']['history_alerts']['unsupported']
    assert checks['both_review']==len(stats['compare']['known']['either_review'])
    save(out/'config.json',dict(code=sha(Path(__file__)),report=sha(report/'status.json'),rows=sha(report/'rows.jsonl'),csv=sha(report/'逐人核查.csv')))
    save(out/'status.json',dict(checks=checks,changed=changed,rows=len(data),valid=len(answers),requests=len(jobs),calls=stats['cost']['calls']))
    print(get(out/'status.json'))
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[1]).parent/sys.argv[2])
