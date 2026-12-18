"""Shared checks for all stages."""
import hashlib, json, math
from pathlib import Path
from . import ROOT

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text("utf8"))

def write(p,x):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:
        json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)

def rows(p):
    with Path(p).open(encoding='utf8') as f:return [json.loads(x) for x in f]

def lines(p,lst):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:
        for x in lst:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')

def use(stage,name):
    p=ROOT/stage
    s=read(p/'status.json')
    assert s['status']=='done' and sha(p/name)==s['files'][name],p/name
    assert read(p/'config.json')['plans']['研究约定.md']==sha(ROOT/'研究约定.md')
    return p/name
