import sys,json,re
from .panel import root,read,obj,dump,sha,raw,rv,tr,epi,rel,fields,prompt,pk,select,seen,stress
from ..classifier_content import features,unpack
import numpy as np
from collections import Counter
def check(plan):
    m=obj(plan/'plan.json')
    assert __debug__ and all(sha(__import__('pathlib').Path(f))==v for f,v in m['files'].items())
    assert m['tasks']==sha(plan/'tasks.jsonl') and m['cases']==sha(plan/'cases.jsonl')
    ts={(z['i'],z['arm']):z for z in read(plan/'tasks.jsonl')}
    assert len(ts)==m['n']<=230 and m['rows']==select()[0] and set(m['rows']).isdisjoint(seen)
    cases=read(plan/'cases.jsonl')
    assert [x['row'] for x in cases]==m['rows']+stress and len({x['sample_id'].split('||')[0] for x in cases})==54
    counts=Counter();gaps=[]
    for x in cases:
        i=x['row'];r=raw[i-1];e=epi[x['sample_id']]
        c,h=unpack(r);f=fields(c)
        _,d,_=features(c,h,(np.zeros(0),np.zeros(0)))
        assert len(h)==199 and x['qid']==f['qid'] and f['result']=='错误'
        assert all(t in h and fields(t)['date']<f['date'] for t in d['可引用历史'])
        assert r['sample_id']==x['sample_id']==tr[i-1]['sample_id'] and x['prediction']==e['prediction']
        u=e['public'][1]['content']
        assert json.loads(u.split('学情记录\n')[1].split('\n预测诊断：')[0])==d and u.startswith("当前题\n"+c+"\n")
        assert x['old']==rv[i-1]['target'] and x['new']==tr[i-1]['selected']
        if x['new']:
            z=rel[x['new'],x['qid']]
            assert z['kind'] in ('同构','变式') and x['relation']==z['shared']+'。'+z['delta']+'。'
            assert all(fields(t)['result']=='正确' for t in h if fields(t)['qid']==x['new'] and fields(t)['date']<f['date'])
        chosen={a:ts[i,k] for a,k in x['slots'].items()}
        assert list(chosen)==list('M' if i in stress else 'CEONM')
        if i not in stress:
            assert chosen['C']['chat']==e['public'] and chosen['E']['chat']==e['teacher']
            mm,nn=[chosen[a]['chat'][1]['content'] for a in 'MN']
            if x['new']:
                assert mm.replace(x['relation'],x['neutral'])==nn
                gaps.append(len(chosen['M']['prompt'])-len(chosen['N']['prompt']))
                counts['visible']+=x['visible']
            else: assert mm==nn
            counts['changed']+=x['new']!=x['old']
            counts['scored_positions']+=5
        for a,z in chosen.items():
            chat=z['chat'];t=chat[1]['content'];ref=json.loads(r['messages'][-1]['content'])
            assert chat[0]==e['public'][0] and prompt(chat)==z['prompt'] and len(z['prompt'])+192<=32768
            assert ref['content'] not in t and ref['reason'] not in t and 'image' not in t.lower()
            if a in 'CE':continue
            assert not re.search(r'\[\d+\]',t) and t.startswith("当前题\n"+c.split('\n',1)[1]+"\n")
            assert u.split('\n预测诊断：')[1]+'\n教师备课（不照抄）\n数学切入点：'+pk[e['id']]['private']+'\n' in t
            k='old' if a=='O' else 'new';q=x[k]
            expected=[]
            if q:
                line=h[x[k+'_event']-1];v=fields(line)
                assert v['date']<f['date'] and v['qid']==q!=x['qid'] and v['result']=='正确'
                if k=='old':assert line in d['可引用历史']
                expected=[line.split('\n',1)[1]]
            assert json.loads(t.split('学情记录\n')[1].split('\n预测诊断：')[0])==dict(d,可引用历史=expected)
    assert len(gaps)==32 and max(map(abs,gaps))<=6
    return dict(counts,api=0,updates=0,n=len(ts),gaps=gaps,plan=sha(plan/'plan.json'))
if __name__=='__main__':
    v=check(root/sys.argv[1]);print(v);dump(root/(sys.argv[2]+'.json'),v)
