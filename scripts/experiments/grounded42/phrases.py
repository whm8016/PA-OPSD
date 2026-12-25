"""Exploratory lexical cross-checks on frozen replies. No labels used to tune a model."""
import datetime as dt
import sys,re
import numpy as np
from . import R,SRC,rows,read,lines,dump,qid,header,sha,card
from .compare import contrast
from ..dk_joint42.history import archive
from ..dk_teacher128.evidence import date

NUMBER=r"[\[【]\s*(\d+)\s*[\]】]"
QUICK=r"你(?:一眼就|一下子就|很快就|[^。！？\n]{0,16}(?:又快又准|算得非常快))"
def observed(now,current,visible,prior,response):
    """A link needs a just-now phrase and a bracketed old number in the same sentence."""
    full={}
    for text in prior:
        key=text.splitlines()[0].strip('[]')
        gap=dt.datetime.fromisoformat(now)-dt.datetime.fromisoformat(date(text))
        assert gap.total_seconds()>0
        full[key]=min(gap.total_seconds(),full.get(key,float('inf')))
    ids={x.splitlines()[0].strip('[]') for x in visible}
    assert ids<=full.keys()
    matches=[];speed=[];markers=[]
    for sentence in re.findall(r'[^。！？\n!?]+[。！？\n!?]?',response):
        if '刚才' in sentence:
            for k in re.findall(NUMBER,sentence[sentence.index('刚才')+2:]):
                if k!=current and k in ids:
                    matches.append(dict(old=k,seconds=full[k],text=sentence.strip()))
        if re.search(QUICK,sentence):
            speed.append(sentence.strip())
        if re.search(r'(?:当时你|你当时|那时你|你之前|上次你|你上次|你也是|那道题里，你|当时，你)[^。！？\n]{0,14}(?:用了|用过|通过|利用|先算|先把|先将|先用|先找|用[“「])',sentence):
            markers.append(sentence.strip())
    return dict(refs=matches,speed=speed,markers=markers,metrics=dict(recent_link=bool(matches),
        day=any(v['seconds']>=86400 for v in matches),week=any(v['seconds']>=604800 for v in matches),
        quick=bool(speed),method=bool(markers),either=bool(speed or markers),
        mastery='已经掌握' in response,no_history=not ids,tag=bool(re.search(NUMBER,response))))

def main(path):
    home=R/path
    summary=read(home/'stats.json')
    assert sha(home/'answers.jsonl')==summary['answers']
    d=home/'phrases';d.mkdir()
    data=rows(home/'answers.jsonl')
    hist=archive(True)
    assert len(hist)==len(data)==140
    obs={};stats={};qs=[v['q'] for v in data];diff={}
    for arm in summary['groups']:
        group=[]
        for (p,e),v in zip(hist,data,strict=True):
            assert p['id']==v['id'] and qid(p)==v['q']
            reply=v[arm]
            a=observed(date(header(p)),v['q'],card(p)['可引用历史'],e['prior'],reply['content'])
            a.update(i=v['i'],qid=v['q'],mark=reply['mark']['code'] if reply['mark'] else None)
            if reply['detail']:assert all(y['old'] in reply['detail']['visible'] for y in a['refs'])
            group.append(a)
        f=d/(arm+'.jsonl')
        lines(f,group)
        vals={k:np.array([u['metrics'][k] for u in group],float) for k in group[0]['metrics']}
        obs[arm]=vals
        counts={k:int(y.sum()) for k,y in vals.items()}
        assert counts['week']<=counts['day']<=counts['recent_link']
        shared={k:sum(bool(y) and 'H' in (t['mark'] or '') for y,t in zip(vals[k],group)) for k in ('quick','method','either')}
        stats[arm]=dict(n=len(group),counts=counts,h_if_marked=shared if group[0]['mark'] else None,sha=sha(f))
        print(arm,counts,shared)
    for key in summary['local']:
        a,b=key.split('-')
        diff[key]={v:contrast(obs[a][v],obs[b][v],qs) for v in obs[a]}
    dump(d/'stats.json',dict(stats=stats,pairs=diff,source=sha(home/'stats.json'),code=sha(SRC/'phrases.py'),
             note='Post hoc wording only. Any match counts once per person. Clock gap uses newest earlier record in full history.'))
if __name__=='__main__':main(sys.argv[1])
