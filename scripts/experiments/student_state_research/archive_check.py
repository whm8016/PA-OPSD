"""Read-only audit of immutable run products, trajectory and permitted disclosure files."""
from common import *
from collections import Counter
from importlib.metadata import version
import csv,ast,zipfile
FAILURES={'seq_42_01','seq_314_01','seq_2026_01','seq_42_02','scope01','handoff01','repeat_fit01'}
def run(out):
    seen={};details=[];refs=[];source_versions=[];errors=[]
    def digest(p):
        if p not in seen:seen[p]=sha(p)
        return seen[p]
    def ok(p,v,fallback=None):
        if p.is_file() and digest(p)==v:return False
        if fallback is not None and fallback.is_file() and digest(fallback)==v:return True
        errors.append(str(p.relative_to(ROOT)));return False
    history=sorted([d for d in RUN.iterdir() if d!=out and (d/'status.json').is_file()],key=lambda d:read(d/'config.json')['started'])
    assert len(history)==sum(d.is_dir() and d!=out for d in RUN.iterdir())
    verified=Counter();versions=Counter();inventory={}
    for d in history:
        status=read(d/'status.json');c=read(d/'config.json')
        assert c['name']==d.name and not c['api'] and not c['gpu'] and not c['sealed'] and (d/'run.log').is_file()
        assert status['status'] in ('failed','done')
        if status['status']=='failed':
            assert (d/'failure.log').is_file()
        for file,v in c['code'].items():
            ok(d/'code'/file,v);verified['snapshots']+=1
        for filename,v in c.get('design',{}).items():
            alt=DOC/'启动前说明.md' if filename=='README.md' else None
            if ok(DOC/filename,v,alt):versions['archived_readme']+=1
            verified['designs']+=1
        for filename,v in status.get('files',{}).items():
            path=d/filename
            ok(path,v['sha256']);verified['outputs']+=1
            if path.is_file():assert path.stat().st_size==v['bytes']
        for manifest in [d/'inputs.json',d/'label_inputs.json']:
            if not manifest.exists():continue
            for k,h in read(manifest).items():
                path=ROOT/k
                assert path.is_relative_to(ROOT) and '..' not in Path(k).parts
                if not path.resolve().is_relative_to(ROOT):
                    # Three named legacy prediction archives are NTFS directory junctions.
                    known={folder/'predictions.jsonl' for folder in [SRC/'budget01',SRC/'budget_ext01',BASE/'direct_train01']}
                    assert d.name=='lock01' and path in known and path.parent.is_junction(),k
                    assert path.resolve()==(Path(os.environ['LOCALAPPDATA'])/'OPSD'/k).resolve(),k
                    verified['legacy_junction_inputs']+=1
                assert not any(t in str(path).lower() for t in ['sealed','holdout','封存'])
                alt=None
                if path.parent==HERE:alt=d/'code'/path.name
                elif path.name=='test_release.py':alt=path.with_name('contract_handoff02.py')
                if ok(path,h,alt):
                    versions['archived_input']+=1
                    source_versions.append(dict(stage=d.name,file=k,source=str(alt.relative_to(ROOT))))
                verified['inputs']+=1
        if (d/'seal.json').exists():
            seal=read(d/'seal.json');home=d/'release'
            ok(home/'manifest.json',seal['manifest'])
            for k,h in seal['files'].items():ok(home/k,h);verified['releases']+=1
        for path in sorted(d.rglob('*')):
            if path.is_file():
                assert path.resolve().is_relative_to(d)
                inventory[path.relative_to(RUN).as_posix()]=digest(path)
                if path.parent!=d and path.parent.name!='code' and path.suffix=='.npz' and status['status']=='done':
                    with zipfile.ZipFile(path) as z:
                        assert z.namelist() and z.testzip() is None,path
                    verified['nested_npz_crc']+=1
        if (d/'inventory.json').exists() and c['stage']=='archive_check':
            for name,v in read(d/'inventory.json').items():
                ok(RUN/name,v);verified['previous_inventory']+=1
        details.append(dict(stage=c['stage'],archive=d.name,arguments=' '.join(map(str,c['args'])),started=c['started'],
            status=status['status'],seconds=round(status['elapsed'],2),storage_at_start=c['free'],gpu=c['gpu'],api=c['api'],
            sealed=c['sealed'],status_sha256=digest(d/'status.json'),code_files=len(c['code'])))
    files=[*HERE.glob('*.py'),*(ROOT/'tests/student_state_research').glob('*.py')]
    for f in files:
        ast.parse(f.read_text('utf8'),filename=f.name);verified['parsed_python']+=1
    for doc in [*DOC.glob('*.md'),HERE/'README.md',source('appendix01')/'实测附表.md']:
        if not doc.is_file():errors.append(str(doc));continue
        content=doc.read_text('utf8')
        links=re.findall(r'\]\(([^)\n]+)\)',content)+re.findall(r'^\[.+?\]:\s*(\S+)',content,re.M)
        for link in links:
            if link.startswith(('https://','http://','#','mailto:')):continue
            dest=link.split('#')[0].replace('%20',' ')
            if not (doc.parent/dest).exists():errors.append(str(doc.name)+' -> '+dest)
            verified['links']+=1
        refs.append(doc)
    for k in ['handoff_verify03','replay_check02','board_verify02','structure_parity01','seq_replay01','tables01','ms_score01','part_final02','rank_score02','structure_score02','contrast_score01','rank_decomp01','repeat_score01','novel_score01','next_fit01','seqscore01','relfit01','figures02']:
        source(k)
    failed={v['archive'] for v in details if v['status']=='failed'}
    assert FAILURES<=failed and all(k in FAILURES or k.startswith('receipt') for k in failed)
    with (out/'stages.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
    save(out/'historical_sources.json',source_versions)
    save(out/'environment.json',{k:version(k) for k in ['numpy','orjson','scikit-learn','scipy','torch','sympy','numba','playwright']})
    save(out/'inventory.json',inventory)
    save(out/'issues.json',errors)
    # All artefacts are read-only. Sign the documents and source versions under review.
    sign(out,refs+files+list(HERE.glob('*.tsv')))
    lines(out/'samples.jsonl',details)
    summary=dict(stages=len(details),done=sum(x['status']=='done' for x in details),failed=sorted(failed),checks=verified,
                 preserved=versions,disagreements=len(errors),distinct_files=len(seen),archive_files=len(inventory),api=0,sealed=False,gpu=False,disk_free=disk())
    save(out/'verified.json',summary)
    print(summary,errors[:15])
    assert not errors,errors[:15]
