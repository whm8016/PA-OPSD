from .blind import *
import shutil
hidden()
src=R/'blind01'
res=read(src/'summary.json')
assert res['requests']==137 and res['voted']==77 and read(src/'config.json')['prompt']==PROMPT
jobs=build('p0_full01')
assert jobs==rows(src/'jobs.jsonl')
dest=R/sys.argv[1];dest.mkdir()
for f in src.glob('[0-9][0-9][0-9].json'):
 shutil.copyfile(f,dest/f.name)
todo=[j for j in jobs if j['options'] and not (dest/('%03d.json'%(j['i']+1))).exists()]
assert len(todo)==14
lines(dest/'pending.jsonl',todo)
dump(dest/'reuse.json',dict(reused=77,parent=sha(src/'summary.json'),requests_before=137,cap=180))
evaluate(dest,todo,4600)
summarize(dest,jobs)
