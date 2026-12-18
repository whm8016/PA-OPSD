from pathlib import Path
import sys,hashlib,csv
from .retrieve import hashfile
from ..tutor_repair.task import read,rows,write,digest
def run(o):
    o.mkdir()
    root=o.parent
    idx={}
    for d in sorted(root.glob('weights*')):
        if not (d/'download.jsonl').is_file():continue
        for x in rows(d/'download.jsonl'):
            tag=x['tag'];loc=d/tag
            src=root/x['run']/'result'
            assert hashfile(loc/'adapter_model.safetensors')==x['sha']==read(src/(tag+'_receipt.json'))['sha']
            assert digest(d/(tag+'_receipt.json'))==digest(src/(tag+'_receipt.json'))
            for f in ['README.md','adapter_config.json']:
                if not (loc/f).exists():
                    with (loc/f).open('xb') as w:w.write((src/tag/f).read_bytes())
                assert digest(loc/f)==digest(src/tag/f)
            idx[x['run']+'/'+tag]=dict(path=loc.relative_to(root).as_posix(),sha=x['sha'],cfg=digest(loc/'adapter_config.json'))
    assert len(idx)==13
    write(o/'adapters.json',idx)
    with (o/'分数与首引.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['模型','视图','当前题','共同旧题','错方序号','对方序号','错方首引','对方首引','两侧都正确且为共同题','固定前文错方分差','固定前文对方分差'])
        for m in ['parent','live1','live2','live3','frozen3','once3','plain3']:
            for v in ['native','first','last']:
                k=root/'order_eval01'/(m+'_'+v)
                groups=read(str(k)+'_pairs.json')
                generated=read(str(k)+'_reads.json')
                for j,a in enumerate(groups):
                    w.writerow([m,v,a['current'],a['h'],a['no'],a['yes'],generated[2*j]['h'],generated[2*j+1]['h'],
                                a['strict'],a['no_gap'],a['yes_gap']])
    print(len(idx),'adapters checked')
if __name__=='__main__':run(Path(sys.argv[1]))
