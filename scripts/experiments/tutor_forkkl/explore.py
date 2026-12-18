"""Inspect the teacher's probability for the next actual token along an archived trajectory."""
from .plan import *
def build(o):
    root=o.parent;d=root/'fit01/result'
    assert digest(d/'score.jsonl')==read(root/'recheck_fit01/passed.json')['score']
    tok=Tokenizer.from_file(str(TOK))
    seen={t['i']:t for t in inputs()}
    table=[]
    for x in rows(d/'score.jsonl'):
        t=seen[x['i']]
        assert t['paths'][x['path']]==x['roll']
        def piece(i):
            text=tok.decode([i],skip_special_tokens=False)
            return text if '�' not in text else f'字节词元 {i}'
        entry=dict(i=x['i'],path=x['path'],q=t['prompts']['plain'][1]['content'].split('学情记录')[0],
            original=t['prompts']['copy'][2]['content'],generic=t['prompts']['generic'][3]['content'].split('\n',1)[1],
            skill=t['prompts']['skill'][3]['content'].split('\n',1)[1],answer=tok.decode(x['roll'],skip_special_tokens=True),
            text=[piece(i) for i in x['roll']],top={k:[piece(i) for i in v] for k,v in x['top'].items()},
            diff=[j for j,(a,b) in enumerate(zip(x['top']['generic'],x['top']['skill'])) if a!=b],
            prob=x['observed'],candidate={k:dict(a,word=piece(a['token'])) for k,a in x['candidate'].items()})
        table.append(entry)
    assert len(table)==72
    html=(HERE/'explore.html').read_text('utf8').replace('__ROWS__',json.dumps(table,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))
    o.mkdir();dest=o/'学习信号.html';dest.write_text(html,'utf8')
    write(o/'receipt.json',dict(data=digest(d/'score.jsonl'),html=digest(dest),n=len(table)))
if __name__=='__main__':build(Path(sys.argv[1]))
