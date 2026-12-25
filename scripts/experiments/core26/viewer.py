"""Self-contained local review of paired public responses. No account identifiers."""
import json,sys,base64
from .figures import verified as image_keys, ROOT as IMAGES
from . import *
from .plan import SPECS,DATA
from .math_check import rubric
from ..dk_teacher128.evidence import date
from ..grounded42.readout import normalize

def explanation(scored):
    """Only the rubric's reason field. Never display transport data or private model fields."""
    rec=scored['record']
    if not rec:
        assert scored['mean4'] is None and scored['scores'] is None
        return None
    f=Path(rec['source'])
    assert sha(f)==rec['sha'] and rec['scores']==scored['scores']
    if f.suffix=='.score':
        a=read(f)
        assert a['key']==scored['key'] and a['scores']==scored['scores']
    else:
        assert f.suffix=='.jsonl' and 'arm' in rec and sha(rec['text'])==rec['text_hash']
        # The same student can get the same five scores under multiple original arms.
        candidates=[x for x in rows(f) if x['arm']==rec['arm'] and x['id']==scored['id']]
        assert len(candidates)==1 and candidates[0]['content_scores']==scored['scores']
        a=candidates[0]
    reason=a.get('reason')
    assert reason is None or isinstance(reason,str)
    return reason or None

def write_page(dest,data):
    template=(S/'pairs.html').read_text('utf8')
    assert template.count('__DATA__')==1
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    with (dest/'首答对照.html').open('x',encoding='utf8') as out:
        out.write(template.replace('__DATA__',raw))

def build(tag,label,grade='none',figures='none',opportunities='none'):
    dest=R/tag;dest.mkdir()
    d=R/label;stats=read(d/'verified.json');dev=rows(DATA/'dev.jsonl')
    assert sha(d/'summary.json')==stats['summary'] and sha(d/'verdicts.jsonl')==stats['verdicts']
    records=rows(d/'verdicts.jsonl');summary=read(d/'summary.json')
    idx={(x['arm'],x['i']):x for x in records};rules=rubric()
    scores={};scoreboard={}
    if grade!='none':
        g=R/grade;m=read(g/'verified.json')
        assert all(sha(g/name)==v for name,v in m['files'].items())
        scores={k:rows(g/(k+'.jsonl')) for k in SPECS}
        scoreboard=read(g/'summary.json')
    art={};table={};definitions={};extended={};ideas={};deps={}
    if figures!='none':
        f=R/figures;v=read(f/'verified.json')
        assert v['primary']==stats['verdicts'] and v['source']==sha(R/'figures01/verified.json')
        assert all(sha(f/k)==s for k,s in v['files'].items())
        definitions=image_keys('figures01')
        extended={(x['arm'],x['i']):x for x in rows(f/'decisions.jsonl')}
        table=read(f/'summary.json')
        assert len(extended)==1120
        for ref in definitions.values():
            for pic in ref['figures']:
                art[pic]=base64.b64encode((IMAGES/'images'/pic).read_bytes()).decode('ascii')
        deps['pictures']=sha(f/'verified.json')
    if opportunities!='none':
        f=R/opportunities;v=read(f/'verified.json')
        assert v['ratings']==sha(d/'verified.json') and v['inputs']==sha(R/'links02/verified.json')
        src=R/'links02/examples.jsonl'
        assert sha(src)==read(R/'links02/verified.json')['inputs'][src.name]
        ideas={m['i']:m for m in rows(src)}
        deps['links']=sha(f/'verified.json')
    support=R/'supplement03'
    supplement={}
    if (support/'verified.json').exists():
        version=read(support/'verified.json')
        assert version['sources']['ratings01']==sha(d/'verified.json')
        assert version['files']['detail.jsonl']==sha(support/'detail.jsonl')
        supplement={(z['arm'],z['i']):z for z in rows(support/'detail.jsonl')}
        assert len(supplement)==1120
        deps['supplement']=sha(support/'verified.json')
    weak_meta=R/'quality01';risk_by_person={}
    if (weak_meta/'verified.json').exists():
        snapshot=read(weak_meta/'verified.json')
        assert snapshot['plan']==sha(R/'plan.json') and sha(weak_meta/'dev.jsonl')==snapshot['files']['dev.jsonl']
        risk_by_person={row['row']:row['flags'] for row in rows(weak_meta/'dev.jsonl')}
        deps['history_evidence']=sha(weak_meta/'verified.json')
    order={};od=R/'sequence01'
    if (od/'verified.json').exists():
        chk=read(od/'verified.json')
        assert sha(od/'detail.jsonl')==chk['files']['detail.jsonl']
        for v in rows(od/'detail.jsonl'):
            item=idx[v['arm'],v['i']]
            assert all(v[f]==item[f] for f in item)
            if v['stage'] in ['F','L','U']:
                order[v['arm'],v['i']]=dict(kind=v['stage'],piece=v['fragment'],explanation=v['why'])
        assert len(order)==chk['slots']
        deps['order']=sha(od/'verified.json')
    people=[]
    for i,x in enumerate(dev,1):
        p=dict(i=i,problem=normalize(header(x).split('知识点:')[0].split(']\n',1)[1]),
            diagnosis=x['prediction'],history=[normalize(e.split('时间:')[0])+'　'+e[-2:] for e in sorted(card(x)['可引用历史'],key=date)],
            strict=idx['raw',i]['strict'],image=idx['raw',i]['image'],reference=rules.get(qid(x)),samples={})
        assert all(idx[k,i]['note']==idx['raw',i]['note'] for k in SPECS)
        public=x['public'][1]['content']
        assert '教学策略：' in public and '教师备课' not in public
        p.update(note=idx['raw',i]['note'],q=qid(x),weak=risk_by_person.get(i,{}),strategy=public.split('教学策略：')[-1].splitlines()[0],
            summary={k:v for k,v in card(x).items() if k!='可引用历史'})
        if definitions:
            ref=definitions[qid(x)]
            p['origin']={key:ref[key] for key in ['need','kind','figures','relation','trap','answer','q']}
        if ideas:
            assert ideas[i]['q']==qid(x)
            p['idea']={key:ideas[i][key] for key in ('meaning','prior','note','related')}
        for k in SPECS:
            v=idx[k,i];assert v['id']==x['id']
            if scores:assert scores[k][i-1]['id']==x['id']
            a={key:v[key] for key in ['tokens','code','kind','quote','response','cap','never','outside','tied','visible','recoverable']}
            a['letter']=chr(v['index']+97)
            if (k,i) in order:a['order']=order[k,i]
            if supplement:
                others=supplement[k,i]
                assert others['q']==p['q']
                a['other']=others['extra_ids']
                a['explicit']=others['explicit']
                a['openQuestion']=others['question']
                a['linkedStep']=others['linked_step']
            if scores:
                a['mean4']=scores[k][i-1]['mean4']
                a['dimensions']=scores[k][i-1]['scores']
                a['judge']=explanation(scores[k][i-1])
            if extended and p['image']:
                b=extended[k,i]
                assert b['kind']==p['origin']['kind'] and b['q']==qid(x)
                a['pic']={key:b[key] for key in ['unseen','math','quote','type']}
            p['samples'][k]=a
        people.append(p)
    counts={s:summary[s]['tally'] for s in ['all','strict']}
    assert all(p['image']==(p['reference'] is None) for p in people)
    write_page(dest,dict(rows=people,counts=counts,scores=scoreboard,images=art,pictures=table))
    dump(dest/'verified.json',dict(people=140,answers=len(idx),contents=grade!='none',sha=sha(dest/'首答对照.html'),
        source=sha(S/'pairs.html'),program=sha(__file__),dependencies=deps,summary=stats['summary'],grade=None if grade=='none' else sha(g/'verified.json'),api=0))
if __name__=='__main__':build(*sys.argv[1:])
