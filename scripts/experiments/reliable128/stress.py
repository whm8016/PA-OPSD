"""Additional local stress check. Do not use the perturbed texts as training data."""
from . import *
from .anchors import normalize
from .checks import rejected
from .guard import validate
from collections import Counter

def note_source(t,loc):
    text=t['T0']
    a=text.index('教学示范中可参考的片段（仅供备课）')
    b=text.index('请按给定学情',a)
    out=[]
    for item in loc['T0']:
        left,right=item['chars']
        assert text[left:right]==item['quote']
        part='opening' if right<=a else 'example' if a<=left<b else 'advice'
        out.append(dict(tag=item['tag'],quote=item['quote'],part=part,contextual=t['i']==56 and item['tag']=='M'))
    return out

def select(t,k,loc):
    for letter in 'PSM':
        choices=[v for v in loc[k] if v['tag']==letter]
        if not choices:continue
        u=choices[0]
        quote=u['sentence']['text'].strip()
        if letter=='M':
            # Keep the antecedent if the issue depends on earlier context.
            quote=t[k].split('请按给定学情')[0].split('教学示范中可参考的片段（仅供备课）')[-1].strip()
        assert u['quote'] in quote and quote in t[k]
        return dict(fragment=quote,trigger=u['quote'],kind=letter,context='passage' if letter=='M' else 'sentence')

def assess(raw,draft,spans,evidence):
    rows=[]
    original,_,_=inputs()
    for t,z,u,v,expert in zip(raw,draft,spans,evidence,original,strict=True):
        assert t['i']==z['i']==u['i']==v['i']
        assert t['id']==expert['id']
        validate(t,z)
        v0=t['T0'].split('教学示范中可参考的片段（仅供备课）')[1].split('请按给定学情')[0]
        x=dict(i=t['i'],q=t['q'],source=t['source'],old17=('original17'in u),teacher=note_source(t,u),
               reused_original17=bool('original17'in u and normalize(u['original17']['quote'])[0] in normalize(v0)[0]))
        original_text=normalize(expert['content'])[0]
        excerpt=normalize(v0)[0]
        start=0;spans_in_original=[]
        for line in v0.splitlines():
            q=normalize(line)[0]
            if not q:continue
            left=original_text.index(q,start)
            start=left+len(q)
            spans_in_original.append([left,start])
        assert spans_in_original
        x['teacher_source']=dict(expert_sha=digest(expert['content']),example_sha=digest(v0),
            whole=original_text==excerpt,one_span=excerpt in original_text,
            normalized_ranges=spans_in_original)
        for a,b in [('R0','R3'),('T0','T3')]:
            pair=select(t,a,u)
            assert bool(pair)==bool(set(v[a])&set('PSM'))
            clean='先把题目告诉你的条件和要回答的问题分别说出来。'
            positive=z[b]+'\n'+clean
            good=not rejected(t,z,b,positive)
            x[a]=dict(positive_ok=good,has_negative=bool(pair),pair=pair)
            if pair:
                negative=z[b]+'\n'+pair['fragment']
                assert pair['fragment'] not in z[b]
                x[a].update(rejected=rejected(t,z,b,negative),category=pair['kind'])
        rows.append(x)
    s={}
    for key in ('R0','T0'):
        s[key]={}
        for group,part in [('all',rows),('old17',[x for x in rows if x['old17']]),('rest111',[x for x in rows if not x['old17']])]:
            hit=[x[key]for x in part if x[key]['has_negative']]
            s[key][group]=dict(n=len(part),eligible=len(hit),rejected=sum(v['rejected'] for v in hit),
                good_accepted=sum(x[key]['positive_ok'] for x in part),
                both=sum(v['rejected'] and v['positive_ok'] for v in hit),
                categories={ch:dict(n=sum(t['category']==ch for t in hit),
                    rejected=sum(t['category']==ch and t['rejected'] for t in hit)) for ch in 'PSM'},
                not_flagged=[x['i']for x in part if x[key]['has_negative']and not x[key]['rejected']])
    sources={}
    for names in ('P','PS','HPS','M','PSM','HPSM','A'):
        d={x['i']:{v['part'] for v in x['teacher'] if v['tag'] in names} for x in rows}
        sources[names]=dict(n=sum(bool(v)for v in d.values()),
                            **{p:sum(p in v for v in d.values())for p in ['example','opening','advice']},
                            opening_people=[i for i,v in d.items()if 'opening'in v])
    s['location']=sources
    s['original17_in_teacher']=sum(x['reused_original17']for x in rows)
    s['expert_excerpt']=dict(n=len(rows),all_lines=sum(bool(x['teacher_source']['normalized_ranges']) for x in rows),
        whole=sum(x['teacher_source']['whole'] for x in rows),one_span=sum(x['teacher_source']['one_span'] for x in rows))
    s['frozen_screen']=sha(SRC/'guard.py')
    return rows,s

if __name__=='__main__':
    from .arbiter import reviewer,notes,apply_reading,compose
    from .anchors import anchors
    desk=reviewer()
    for n in [1,2]:
        for (i,k),v in notes(n).items():desk[i][k]=apply_reading(desk[i][k],v['action'])
    a,s=assess(cases(),compose(),anchors(desk),list(desk.values()))
    for k in ('R0','T0'):
        print(k,{g:{n:z for n,z in v.items() if n!='not_flagged'}for g,v in s[k].items()})
    print(s['location'])
