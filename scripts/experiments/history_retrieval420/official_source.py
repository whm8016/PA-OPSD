"""Compare each public prefix with XES's last-error window and upstream artifacts."""
from pathlib import Path
import sys,subprocess,json
from .live_gpu import ROOT,rows,dump,sha
from ..study_cards import time_boundary as tb
from ..study_cards.classifier_content import unpack
from .cardpool import lines

repo=Path('data/longtutor/repo')
commit='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
def run(out):
    assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==commit
    for name in ['compute_history_stats','data_processing','eval_ai_tutor']:
        (out/(name+'.py.txt')).write_bytes(subprocess.check_output(['git','-C',repo,'show',commit+':scripts/'+name+'.py']))
    folder=repo/'data/XES3G5M'
    tb.SEQUENCES=out/'sequences_selected.jsonl'
    blob=subprocess.check_output(['git','-C',repo,'show',commit+':data/XES3G5M/sequences_long.jsonl'])
    source=ROOT/'pool01/public.jsonl'
    public=rows(source)
    assert len(public)==560
    users={r['sample_id'].split('||')[0] for r in public}
    tb.SEQUENCES.write_bytes(b''.join(t+b'\n' for t in blob.splitlines() if str(json.loads(t)['uid']) in users))
    dump(out/'config.json',dict(commit=commit,code=sha(Path(__file__)),original=str(tb.RAW),prefix=sha(source),api=0))
    audit=tb.verify_order(public)
    originals={r['sample_id'].split('||')[0]:unpack(r) for r in public}
    assert len(originals)==560
    checked=set()
    with (folder/'history_features_lastq.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            s=json.loads(line)
            k=str(s['uid'])
            if k in originals:
                assert originals[k]==(s['question_info'],s['history_info'])
                checked.add(k)
    assert len(checked)==560
    lines(out/'verified.jsonl',audit)
    info={}
    for split,g in [('train',audit[:420]),('dev',audit[420:])]:
        info[split]=dict(n=len(g),events=len(g)*200,tied_users=sum(bool(t['same_positions']) for t in g),
            tied=sum(len(t['same_positions']) for t in g),after_excluded=sum(t['after_current_same_timestamp'] for t in g),
            same_q=sum(len(t['same_qid_positions']) for t in g))
    print(info);dump(out/'status.json',info)
if __name__=='__main__':run(Path(sys.argv[1]))
