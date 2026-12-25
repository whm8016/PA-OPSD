"""Recalculate the first six groups, seven probes and archived report without inference or network."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import statistics
import sys
from urllib.parse import unquote
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'outputs/pa_opsd/grounded42_20261220_r1'
def obj(name):
    return json.loads((BASE/name).read_text('utf8'))
def records(name):
    with (BASE/name).open('r',encoding='utf8') as f:
        for line in f:
            yield json.loads(line)
def digest(path):
    with path.open('rb') as fd:
        h=sha256()
        for chunk in iter(lambda:fd.read(1024*1024),b''):
            h.update(chunk)
        return h.hexdigest()

def close(a,b,tol=1e-9):
    if not math.isclose(a,b,rel_tol=0,abs_tol=tol):
        raise ValueError((a,b))

def dev():
    groups=['start','a','b','rawce','clean','cleance']
    stats=obj('pair05/stats.json')
    audit=obj('attest05/verified.json')
    page=obj('pair05/explorer.json')
    proof=obj('opinions05/proof.json')
    assert page['stats']==audit['stats']==proof['stats']==digest(BASE/'pair05/stats.json')
    assert proof['source']==audit['tag']=='pair05'
    assert page['html']==digest(BASE/'pair05/逐人对照.html')
    assert stats['answers']==digest(BASE/'pair05/answers.jsonl')
    assert audit['groups']==stats['groups']==groups
    assert audit['answers']==page['answers']==audit['judged']==840
    assert audit['calls']==stats['calls']==551 and audit['retries']==3
    answers=list(records('pair05/answers.jsonl'))
    assert len({x['id'] for x in answers})==len(answers)==140
    assert len({x['q'] for x in answers})==92
    assert sum(not x['image'] for x in answers)==86
    result={}
    fields=['history_score','strategy_score','coherence_score','comprehension_score']
    for g in groups:
        score=[]
        counts=Counter()
        for i,x in enumerate(answers,1):
            y=x[g]
            assert y['content'] and all(x[k]==y['mark'][k] for k in ('i','id','q'))
            assert x['i']==i
            values=[y['scores'][k] for k in fields]
            assert all(1<=v<=5 for v in values)
            score.append(sum(values)/4)
            codes=set(y['mark']['code'])
            assert ('I' in codes)==x['image']
            counts.update(codes)
            counts['safe_step']+=int('P' in codes and not codes&set('HOKD'))
        close(statistics.mean(score),stats['stats'][g]['mean']['mean4'])
        for k in ['H','M','O','K','D','safe_step']:
            assert counts[k]==stats['stats'][g]['local'][k],(g,k)
        result[g]=dict(content=statistics.mean(score),no_evidence=counts['H'],
             wrong_sign=counts['O'],math_error=counts['M'],safe=counts['safe_step'])
    for name,tests in stats['pairs'].items():
        g,h=name.split('-')
        close(result[g]['content']-result[h]['content'],tests['mean4']['mean'])
    return result

def forward():
    folder='probe_fit01/'
    check=obj('check01/stats.json')
    receipt=obj(folder+'verified.json')
    assert receipt['sha']==digest(BASE/folder/'result/measurements.jsonl')
    assert check['source']==digest(BASE/'check01/rows.jsonl')
    assert check['verified']==digest(BASE/folder/'verified.json')
    assert receipt['updates']==receipt['fit']==receipt['api']==0
    assert receipt['first_replayed']
    question=['math','state','swap','evolve']
    conditions=['clean','math','state','shuffled','checked','general','evolve']
    delta={k:[] for k in question+['bad']}
    count=0
    userids=set()
    flows=[records(f) for f in [folder+'result/measurements.jsonl','experience01/boundaries.jsonl',
                               'check01/rows.jsonl','experience01/probe.jsonl','inspect01/rows.jsonl']]
    for i,(actual,bound,line,task,compare) in enumerate(zip(*flows,strict=True),1):
        assert i==actual['i']==bound['i']==line['i']==task['i']==compare['i']
        assert actual['id']==bound['id']==line['id']==task['id']
        userids.add(line['id'])
        assert set(actual['conditions'])==set(line['arms'])==set(conditions)
        for key in conditions:
            raw=actual['conditions'][key]
            for side,span,field in [('target','good','question'),('sample','bad','fault')]:
                data=raw[side]
                assert data['first']==len(raw['prompt'])-1
                assert len(data['lp'])==len(task[side])
                count+=len(task[side])
                for lp,t,z in zip(data['lp'],data['token_logit'],data['log_z'],strict=True):
                    close(lp,t-z,5e-6)
                b=bound[span]
                if b:
                    a,c=b['start'],b['end']
                    assert task[side][a:c]==b['token_ids']
                    close(statistics.mean(data['lp'][a:c]),line['arms'][key][field])
                else:
                    assert field not in line['arms'][key]
        m=line['arms']
        for key,g,h in [('math','math','clean'),('state','state','math'),('swap','state','shuffled'),
                        ('evolve','evolve','state'),('bad','evolve','state')]:
            field='fault' if key=='bad' else 'question'
            if field in m[g]:
                value=m[g][field]-m[h][field]
                delta[key].append(value)
                if key=='swap':
                    close(value,compare['swap'])
                    if not compare['is_swap']:
                        close(value,0)
    assert len(userids)==receipt['forward']==128 and count==receipt['positions']==173530
    assert len(delta['bad'])==56
    out={k:statistics.mean(v) for k,v in delta.items()}
    assert sum(v>0 for v in delta['swap'])==50 and sum(v<0 for v in delta['swap'])==51
    close(out['bad'],check['decision']['fault_delta'])
    close(out['evolve'],check['decision']['question_delta'])
    close(out['math'],obj('inspect01/summary.json')['main']['mean'])
    assert (out['bad']<0 and out['evolve']>=-.03)==check['decision']['formal']==False
    return dict(means=out,people=len(userids),positions=count,eligible=len(delta['bad']))

def report():
    v=obj('delivery01/verified.json')
    files=obj('delivery01/inputs.json')
    for path,ref in files.items():
        assert digest(BASE/path)==ref,path
    for suffix,key in [('before.docx','earlier'),('updated.docx','updated'),('inputs.json','inputs')]:
        assert digest(BASE/'delivery01'/suffix)==v[key]
    pdf=BASE/'研究路线增页.pdf'
    assert v['pdf']==digest(pdf) and v['prior_text_changes']==[] and v['range']==[282,302]
    with ZipFile(BASE/'delivery01/before.docx') as a,ZipFile(BASE/'delivery01/updated.docx') as b:
        assert a.namelist()==b.namelist()
        assert [f for f in a.namelist() if a.read(f)!=b.read(f)]==['word/document.xml']
    other=obj('delivery02/verified.json')
    assert other['earlier']==v['updated']==digest(BASE/'delivery02/before.docx')
    assert other['updated']==digest(BASE/'delivery02/updated.docx')
    assert other['inputs']==digest(BASE/'delivery02/inputs.json')
    assert other['range']==[303,306] and not other['prior_text_changes']
    assert other['pdf']==digest(BASE/'同题换人与第一问.pdf')
    more=obj('delivery02/inputs.json')
    assert all(digest(BASE/path)==h for path,h in more.items())
    for folder in ('historyswap01','historycheck01','contrastprep01'):
        name='summary' if folder=='historyswap01' else 'verified'
        info=obj(folder+'/'+name+'.json')
        assert all(digest(BASE/folder/k)==h for k,h in info.get('hashes',info.get('files')).items())
    checked=obj('historycheck01/verified.json')
    assert checked['checks']['pairs']==24432 and checked['checks']['checked']==14651
    assert checked['prior']==digest(BASE/'historyswap01/summary.json')
    assert obj('timing01/verified.json')['source']==digest(BASE/'contrastprep01/verified.json')
    return dict(pages=v['range'],inputs=len(files),pdf=v['pdf'],version=v['updated'],
                extra_pages=other['range'],extra_inputs=len(more),extra_pdf=other['pdf'],latest=other['updated'])

def citations():
    sources=['结果.md','审阅.md','一份示范怎么用.md','原始作答能查到什么.md','基线与裁判能看见什么.md',
             '选旧题与监督核查.md','trace01/17句的监督位置.md','pair05/全表.md','attest05/技术核对.md',
             'inspect01/数学提示和换人.md','evidence05/核对.md','opening01/汇总.md',
             '同题换人能说明什么.md','contrastprep01/两种开场.md']
    docs=[BASE/x for x in sources]+[Path(__file__).with_name('README.md')]
    broken=[]
    hashes={}
    linked=0
    for src in docs:
        hashes[src.relative_to(ROOT).as_posix()]=digest(src)
        for raw in re.findall(r'\]\(([^)\n]+)\)',src.read_text('utf8')):
            if raw.startswith(('http:','https:','#')):continue
            path=unquote(raw.split('#')[0])
            target=(src.parent/path).resolve()
            if not target.exists():
                broken.append((src.name,path))
            linked+=1
    if broken:
        raise ValueError(broken)
    return dict(links=linked,hashes=hashes)

def run():
    if not __debug__:
        raise RuntimeError('Run without -O to enable all file and record checks.')
    result=dict(dev=dev(),forward=forward(),report=report(),docs=citations(),source=digest(Path(__file__)),
                new_requests=0,new_gpu_use=False)
    print(result['dev'],result['forward'],result['report'],result['docs']['links'])
    if len(sys.argv)>1:
        assert len(sys.argv)==2 and re.fullmatch('receipt[0-9]{2}',sys.argv[1])
        dst=BASE/sys.argv[1]
        dst.mkdir()
        with (dst/'verified.json').open('x',encoding='utf8') as f:
            json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)

if __name__=='__main__':
    run()
