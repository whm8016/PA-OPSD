"""Fixed public inputs only, with local references kept out of the GPU panel."""
from pathlib import Path
from ...tutor_repair.task import read,rows,write,add,digest,status,split
from ..time_binding.pack import prompt
from tokenizers import Tokenizer
import sys,shutil
BASE=Path('outputs/pa_opsd/batch_cross_20261217_r1')
PIV=BASE.parent/'pivot_math_20261217_r1'
LINE=BASE.parent/'tutor_lineage_20261216_r1/capture01'
ORIG=BASE.parent/'grounded_opd_bupt_20261215_r1/uniform'
INIT='d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0'
FINAL='bef646c394640ac69a516e1c570847cb7f87bde2f27a57ccdd14bde585724bda'
RAW={'u4':ORIG/'generate/responses.jsonl','t4':PIV/'fit01/result/binary_dev.jsonl','archived':LINE/'result/parent_dev.jsonl'}
def checked(o):
    d=read(o/'done.json')
    for f,h in d['hashes'].items():assert digest(o/f)==h
    return d
def verify(t,x,y):
    assert all(x[k]==y[k] for k in ('id','prediction','prompt'))
    assert prompt(t,x['public'])==y['prompt'] and 0<len(y['tokens'])<=192
    assert t.decode(y['tokens'])==y['content']
    for k,v in status(x,y['content']).items():assert k not in y or y[k]==v
def run(out):
    out.mkdir()
    src=PIV/'panel01/dev.jsonl'
    assert digest(src)=='7e3685cf1a0ad8e0ca123d4fa129cd8e3da205651ed08ddfbb0099775be560ef'
    ref={k:digest(x) for k,x in RAW.items()}
    assert list(ref.values())==['6f7795fbe33da2164cff3691dc3f8f7199da0bed238d4fc59e1ec546ab6b44fd',
      'b9514cb8dde0269b3437a7bcceae4fbfae68acd80947b91ad23da90e6f8f3ca9','5956aa5541f8c03daed89617343f8406e49a29ac073dacb634974ffb97d735ac']
    assert digest(ORIG/'adapter/adapter_model.safetensors')==INIT
    assert digest(PIV/'fit01/result/binary/adapter_model.safetensors')==FINAL
    assert checked(LINE/'result')['steps']==0
    m=read(LINE/'result/setup.json')
    assert (m['base'],m['bs'],m['dev'],m['steps'])==(INIT,16,192,0)
    c=read(ORIG/'generate/config.json')
    assert c['greedy'] and c['max_new_tokens']==192 and c['batch_size']==4 and c['adapter_sha256']==INIT
    assert read(PIV/'audit_fit01/verified.json')['done']==digest(PIV/'fit01/result/done.json')
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    dev=rows(src)
    for x,*ys in zip(dev,*(rows(p) for p in RAW.values()),strict=True):
        assert set(x)=={'id','prediction','prompt','public','j','q'}
        for y in ys:verify(t,x,y)
    assert len({x['id'] for x in dev})==140
    shutil.copyfile(src,out/'dev.jsonl')
    write(out/'manifest.json',dict(code=digest(__file__),plan=digest(BASE/'预案.md'),weights=[INIT,FINAL],refs=ref,
        files={'dev.jsonl':digest(src)},lr=0,seed=1216))
    print('verified',len(dev))
if __name__=='__main__':run(BASE/sys.argv[1])
