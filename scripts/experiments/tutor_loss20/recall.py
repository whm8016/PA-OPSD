"""Join intervention choices and the exact earlier item discussed in the deployed answer."""
import hashlib,math,re,sys
from collections import Counter
from pathlib import Path
from . import R,sha,read,rows,lines,dump,hidden
from .dashboard import checked,METHOD
from .history_review import JOBS
from ..tutor_transfer20 import ROOT as TRANSFER
from ..tutor_transfer20.__main__ import arm_meta

def compare_pair(p,q,pos,neg,task):
    assert task in ('yes','no') and pos!=neg
    def winner(source):
        x,y=source[task][pos],source[task][neg]
        assert all(math.isfinite(u) and 0<=u<=1 for u in (x,y)) and x+y<=1.00001
        return 0 if x==y else (1 if x>y else -1)
    a=winner(p)
    b=winner(q)
    if not a or not b:return 'tie'
    if a==b:return 'original_good' if a==1 else 'original_bad'
    return 'follow' if (a==1)==(task=='yes') else 'reverse'


def codes(answer,labels):
    """Use exactly the same signed ID, cited number, and sentence as the solo read."""
    found={}
    for mention in answer['mentions']:
        if mention['state']!='wrong':continue
        k=mention['number']
        line=mention['sentence'].strip()
        tag=hashlib.sha256(repr((answer['id'],k,line)).encode()).hexdigest()
        z=labels[tag]
        assert (z['sentence'],z['num'],z['qid'])==(line,k,answer['qid'])
        assert z['prior'] and all(m['result']=='错误' for m in z['prior'])
        found.setdefault(k,[]).append(dict(sentence=line,code=z['code']))
    result={n:{r['code'] for r in m} for n,m in found.items()}
    assert any(v&{'C','P'} for v in result.values())==answer['flags']['risk']
    assert any('C' in v for v in result.values())==answer['flags']['claim_wrong']
    return found


def selected(record,answer,labels):
    assert (record['id'],record['qid'])==(answer['id'],answer['qid'])
    mentions=codes(answer,labels)
    if not record['swap']:return None
    p,q=[record['values'][k]['pick'] for k in ('orig','swap')]
    items=set(q['yes'])
    assert len(items)==2 and items==set(q['no'])
    (pos,)=items.intersection(record['good'])
    (neg,)=items.intersection(record['bad'])
    assert pos!=neg
    a,b=[compare_pair(p,q,pos,neg,t) for t in ('yes','no')]
    follows=a==b=='follow'
    assert follows==record['swap']['pick_strict_both']
    lines=mentions.get(neg,[])
    flags={r['code'] for r in lines}
    pair_correct=answer['first']==pos
    return dict(original_right=pos,original_wrong=neg,yes=a,no=b,pass_all=follows,
                pair_first_right=pair_correct,first=answer['first'],pair_first_wrong=answer['first']==neg,
                pair_claim='C' in flags,pair_risk=bool(flags&{'C','P'}),evidence=lines,
                original={k:{n:p[k][n] for n in (pos,neg)} for k in ('yes','no')},swapped=q)


def results(path,arm,key,deck,labels):
    answers=rows(path/(arm+'.jsonl'))
    src=JOBS[arm]/'result/responses.jsonl'
    ret=read(JOBS[arm]/'returned.json')
    assert ret['exit']==0 and sha(src)==ret['files']['result/responses.jsonl']
    assert arm_meta(arm)['sha']==key['adapter']
    assert len(answers)==len(deck)==140 and len({r['id'] for r in deck})==140
    pairs=[]
    for i,(a,d,y) in enumerate(zip(answers,deck,rows(src),strict=True),1):
        assert d['arm']==arm and (y['id'],y['content'])==(a['id'],a['text'])
        v=selected(d,a,labels)
        if v:pairs.append(dict(i=i,qid=a['qid'],arm=arm,**v))
    assert len(pairs)==85 and len({c['qid'] for c in pairs})==64
    z=dict(n=140,eligible=len(pairs),all={k:sum(a['flags'][k] for a in answers) for k in ('risk','claim_wrong','first_right','no_ref')},
       yes=dict(Counter(a['yes'] for a in pairs)),no=dict(Counter(a['no'] for a in pairs)),
       pass_all=sum(a['pass_all'] for a in pairs))
    for k in ('pair_claim','pair_risk','pair_first_right','pair_first_wrong'):
        z[k]=sum(a[k] for a in pairs)
        z[k+'_and_pass']=sum(a[k] and a['pass_all'] for a in pairs)
    assert z['pass_all']==key['pick']
    return z,pairs


def write_report(summary):
    t=['# 模型被问到时能选对旧题，自己讲题还会说错吗','',
      '先给出“答对的那道题”或“答错的那道题”，比较两个完整候选题号含结束括号的概率。再只交换这两题的作答结果重测。在 140 人中，85 人有一对同题型、标签明确的正误题。下面的前五个数字都以 85 人为分母。最后两列分别以“四次都选对”或全体 140 人为基础，列出实际人数。','',
      '|权重|答对问法跟随|答错问法跟随|四次都选对|答对问法总选原正例|首答肯定该错题|四次选对仍肯定|任一旧错题被肯定 / 140|',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,u in summary.items():
        den=u['pass_all']
        matches=(str(u['pair_risk_and_pass'])+'/'+str(den)) if den else '—'
        t.append('|'+ '|'.join(map(str,[METHOD[k][0],u['yes'].get('follow',0),u['no'].get('follow',0),den,
             u['yes'].get('original_good',0),u['pair_risk'],matches,u['all']['risk']]))+'|')
    t+=['','只有同一人、同一题号、同一句、严格更早只有错答、又被肯定的稿才计入。包含说题做对和无过程证据就说算得准、算得快或已掌握，后者未必能被直接证伪。首答没有指明题号时不算成功，也没有因此记一次错误。完整 140 人的引用率及分母见 summary.json，负例的证据原句和反事实概率见 pairs.jsonl。',
       '', '同一问法始终偏好原答对题，可能借助题号、词频、题干、顺序等不变信息，不能只归于位置。能按指令选对与自主辅导不等同，前缀不同，不能用同现关系推断因果。报告不产生评分、训练或新生成。','']
    return '\n'.join(t)


def main(tag,history,transfer):
    hidden()
    assert re.fullmatch('[a-z0-9_]+',tag) and re.fullmatch('[a-z0-9_]+',transfer)
    root=checked(history)
    p=TRANSFER/transfer
    v=read(p/'verified.json')
    assert sha(p/'summary.json')==v['summary'] and v['steps']==v['api']==0
    source=read(p/'summary.json')['groups']
    all_data={}
    for part,sig in v['inputs'].items():
        q=TRANSFER/part
        assert sha(q/'verified.json')==sig
        e=read(q/'verified.json')
        assert e['passed'] and not e['smoke'] and e['records']==sha(q/'people.jsonl')
        pool=rows(q/'people.jsonl')
        for k in dict.fromkeys(r['arm'] for r in pool):
            batch=[r for r in pool if r['arm']==k]
            assert part in source[k]['stages']
            if k in all_data:assert all_data[k]==batch
            else:all_data[k]=batch
    assert set(source)==set(all_data)
    labels={r['key']:r for r in rows(root/'labels.jsonl')}
    out=R/tag
    out.mkdir()
    dump(out/'config.json',dict(history=history,transfer=transfer,scores=sha(p/'verified.json'),source=sha(root/'verified.json'),
         code=sha(Path(__file__)),plan=sha(R/'换题号与真讲解.md'),n=140,pairs=85,api=0,gpu=0))
    a={}
    records=[]
    for k in source:
        a[k],m=results(root,k,source[k],all_data[k],labels)
        if records:
            fields=['i','qid','original_right','original_wrong']
            assert all(all(w[f]==u[f] for f in fields) for w,u in zip(m,records[:85],strict=True))
        records.extend(m)
    dump(out/'summary.json',a)
    lines(out/'pairs.jsonl',records)
    (out/'按要求选和自己讲.md').write_text(write_report(a),'utf8')
    (out/'run.log').write_text('Checked signed answers and both versions of all 85 candidate pairs.\n','utf8')
    dump(out/'verified.json',dict(n=140,pairs=85,arms=list(a),api=0,gpu=0,steps=0,files={x.name:sha(x) for x in out.iterdir()}))
    print(tag,{k:(s['pass_all'],s['pair_risk_and_pass']) for k,s in a.items()})

if __name__=='__main__':
    main(*sys.argv[1:])
