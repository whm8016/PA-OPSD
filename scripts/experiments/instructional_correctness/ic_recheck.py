"""Only retry requests without any valid response. Keep original prompts and scoring."""
import sys,time
from pathlib import Path
from .ic_pair import run,sha,get,save,many
def retry(out,previous):
    root=out.parent;original=root/'prep01'
    prev=root/previous
    for _ in range(1800):
        if (prev/'exit.txt').exists():break
        time.sleep(2)
    assert (prev/'exit.txt').read_text('utf8').strip()=='0'
    cfg=get(original/'config.json')
    assert cfg['code']==sha(Path(__file__).with_name('ic_pair.py'))
    assert sha(original/'jobs.jsonl')==cfg['files'][str(original/'jobs.jsonl')]
    assert cfg['model']=='deepseek-v4-flash'
    dest=out/'retry';dest.mkdir()
    cfg.update(max_tokens=12288,reason='Retry missing outputs only, same limit for both arms',retry_source=sha(Path(__file__)))
    save(dest/'config.json',cfg)
    (dest/'jobs.jsonl').write_bytes((original/'jobs.jsonl').read_bytes())
    assert sha(dest/'jobs.jsonl')==sha(original/'jobs.jsonl')
    if get(prev/'status.json')['stopped']:
        time.sleep(65)
    run(out,dest,cfg['cap'])
if __name__=='__main__':retry(Path(sys.argv[1]),sys.argv[2])
