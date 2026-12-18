"""Locked verification. Keep examples and ordering fixed and vary only the teacher side."""
from .coach import annotated,render,TOKEN,Tokenizer,rows,lines,write,sha,use,DIR

def run(out,source):
    tok=Tokenizer.from_file(str(TOKEN))
    selected=[x for x in annotated(source) if x['part']=='pilot']
    assert len(selected)==123
    tasks=[dict(render(tok,x,rev,'teacher',level=level),arm=level) for x in selected for rev in (False,True) for level in ('eq','names','text')]
    lines(out/'samples.jsonl',tasks)
    cfg=dict(source=source,sha=sha(use(source,'samples.jsonl')),prompts=sha(DIR/'coach.py'),n=len(tasks),actual=len(selected),pilot=24,
        maxlen=max(len(x['ids']) for x in tasks),tokenizer=sha(TOKEN),api=0)
    write(out/'checks.json',cfg);print(cfg)
