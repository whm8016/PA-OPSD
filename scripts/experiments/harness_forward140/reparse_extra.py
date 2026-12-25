"""Check independently produced Content results without sending a request."""
from .target_review import V4
from .reparse import check
from .common import *
import sys
v=V4/'score01'
cfg=read(ROOT/'content01/config.json')
assert all(read(v/'config.json')[k]==cfg[k] for k in ('commit','sha','helper','gold','model','url','temperature','max_tokens'))
info=read(v/'verified.json')
assert info['n']==info['ok']==140 and info['sha']==sha(v/'results.jsonl') and info['reused']==0
check(Path(sys.argv[1]),[v/'results.jsonl'])
