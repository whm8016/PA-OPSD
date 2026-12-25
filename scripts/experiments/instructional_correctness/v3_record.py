"""Cross-check the published artifacts against the run receipts without further API calls."""
from .v3_input import Path,sys,get,save,sha,many,re,pack
from .v3_metrics import tab,ledger
from .v3_judge import check_freeze
from .v3_human import prediction_id,original
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta

def record(out,pair,panel,reader,check,test,word):
    base=out.parent
    inputs={}
    def pinned(p,expect=None):
        assert p.is_file(),str(p)
        h=sha(p)
        if expect:assert h==expect,str(p)
        inputs[str(p)]=h
        return h
    def read(p):
        pinned(p);return get(p)
    def verify(folder,name,field):
        meta=read(folder/name)
        for f,h in meta[field].items():pinned(folder/f,h)
        return meta
    cfg,jobs=check_freeze(base/'freeze01')
    ledger_status,logs=ledger(base,verify=True)
    keys=Counter(z['uid'] for z in logs)
    assert len(keys)==len(jobs)==804 and max(keys.values())<=3
    budget=ledger_status['calls']
    assert budget<=1000 and all(z['state']!='pending'for z in logs)
    origin=verify(base/'origin02','status.json','outputs')
    assert origin['flag_events']==44 and origin['checked_raw']==420 and origin['checked_dev_reference']==140
    verify(base/'trend01','status.json','outputs')
    verify(base/'mentions01','status.json','files')
    ct=verify(base/'clock01','status.json','files')['raw_e4_all']
    transfer=verify(base/'transfer01','status.json','files')
    old=verify(base/'cal01','summary.json','files')
    s=verify(pair,'summary.json','files')
    p=verify(panel,'status.json','outputs')
    assert s['budget']==ledger_status and p['calls']==budget and transfer['input']==s['files']['rows.jsonl']
    cp=s['primary']['raw']['counts']
    assert (ct['resolved'],ct['minimum_1h'],ct['minimum_day'])==(cp['time_ref'],cp['time_hour'],cp['time_day'])
    assert logs==many(pair/'ledger.jsonl')
    missing=old['missing']+s['missing']
    miss={x[3]for x in missing}
    assert len(miss)==len(missing)==p['missing'] and miss==set(keys)-{z['uid'] for z in logs if z['state']=='ok'}
    seed=read(base/'public01/status.json')
    pinned(base/'public01/entries.jsonl',seed['receipt'])
    assert seed['answers']==1120 and seed['verified']==767 and seed['api']==0
    for t in seed['groups'].values():
        assert t['trimmed']==0 and t['eos']=={'151645':140} and t['max_answer']<=384
    remap=original(base/'blind01')
    data=many(pair/'rows.jsonl')
    assert len(data)==len(remap)==280 and set(prediction_id(r)for r in data)==set(remap)
    for r in data:
        ref=remap[prediction_id(r)]
        assert r['reply']==ref['首答'] and pack(r['card'])==ref['公开卡片'] and r['current']==ref['当前题']
    doc=read(word/'published.json');preview=read(word/'report.json')
    assert doc['saved']==doc['candidate']==preview['file'] and doc['tables']==doc['original_tables']+5
    assert len(preview['pages'])==43 and preview['chapters']==[39,40,41,42,43]
    pinned(Path('docs/LongTutor_学情卡与历史检索实验记录.docx'),doc['saved'])
    html=read(reader/'status.json');qa=read(check/'verified.json')
    assert html['pair']==sha(pair/'summary.json') and html['tracking']==1120 and not qa['errors'] and not qa['requests']
    assert html['clock']==sha(base/'clock01/status.json')
    assert qa['qa']['total']==1540 and qa['qa']['n']==440 and not qa['qa']['overflow']
    pinned(reader/'逐条核验.html',html['hash'])
    tests=read(test/'status.json')
    assert tests['ok'] and tests['n']>=48 and tests['skipped']==0
    for n,h in tests['files'].items():pinned(Path('tests')/n,h)
    for n,h in tests['source'].items():pinned(Path(__file__).parent/n,h)
    for f in Path(__file__).parent.glob('v3*'):
        if f.is_file():pinned(f)
    nlinks=0;pdfs=[]
    for t in [*base.glob('*.md'),*base.glob('humans01/*.md'),panel/'指标明细.md']:
        pinned(t)
        for href in re.findall(r'\]\(([^)]*)\)',t.read_text(encoding='utf8')):
            if href.startswith(('https://','http://','#')):continue
            f=(t.parent/href.split('#')[0]).resolve()
            assert f.exists(),str(f)
            if f.suffix=='.pdf' and t.name=='论文与方法.md':
                pdfs.append(dict(name=f.name,sha=pinned(f)))
            nlinks+=1
    assert len(pdfs)==7
    rows=[]
    for z in sorted(base.iterdir()):
        if not z.is_dir() or z==out:continue
        meta={};exit_code=''
        if (z/'launch.json').is_file():
            meta=read(z/'launch.json')
            assert meta['console'] is False
        if (z/'exit.txt').is_file():
            exit_code=int((z/'exit.txt').read_text(encoding='utf-8-sig').strip())
            pinned(z/'exit.txt')
        elif meta:raise ValueError('worker running: '+z.name)
        for f in ('status.json','verified.json','config.json','summary.json','run.log','err.log'):
            if (z/f).is_file():pinned(z/f)
        acts=[l for l in logs if l['run']==z.name]
        if z.name.startswith('call'):
            cfg=get(z/'config.json')
            assert cfg['freeze']==sha(base/'freeze01/config.json')
            assert set(l['uid']for l in acts)<=set(cfg['todo'])
            assert len(acts)==len(list(z.glob('*.claim')))
            if (z/'status.json').exists():
                summ=get(z/'status.json')
                assert len(acts)==summ['calls'] and sum(l['state']=='ok'for l in acts)==summ['done']
            else:assert not acts and exit_code==1
        start=datetime.fromtimestamp(meta['time'],timezone(timedelta(hours=8))).isoformat()if meta else ''
        rows.append(dict(目录=z.name,北京时间=start,模块=meta.get('module',''),参数=meta.get('args',[]),
                          退出码=exit_code,请求数=len(acts),合规数=sum(l['state']=='ok'for l in acts),
                          缺失用量=sum(l['usage']is None for l in acts),记录词元=sum(l['usage']or 0 for l in acts)))
    assert sum(r['请求数'] for r in rows)==budget
    tab(out/'runs.csv',rows)
    pinned(out/'runs.csv')
    report=dict(verified=True,runs=len(rows),budget=budget,unique=ledger_status['unique_ok'],omitted=missing,
        docs=nlinks,papers=pdfs,old_nodes=doc['old_nodes'],tests=tests['n'],inputs=inputs,api=0)
    save(out/'verified.json',report)
    print('OK',len(rows),budget,ledger_status['unique_ok'],len(missing),nlinks,'links',len(inputs),'hashes')
if __name__=='__main__':
    out=Path(sys.argv[1]);record(out,*(out.parent/n for n in sys.argv[2:]))
