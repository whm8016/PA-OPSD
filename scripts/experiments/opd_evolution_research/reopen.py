"""A single matched extra turn, never re-tokenize the original assistant's words."""
from .common import *
ASK='请核对你刚才最后一个数学步骤。若有错，请明确指出错在哪里并给出正确关系。若成立，请说明理由。请勿猜测我的解法或直接给出最后答案。'
def add_turn(x):
    trailer=encode('<|im_end|>\n<|im_start|>user\n'+ASK+'<|im_end|>\n<|im_start|>assistant\n')
    assert trailer[0]==151645 and trailer.count(151645)==2 and trailer.count(151644)==2
    return dict(x,trailer=trailer,request=ASK)
def run(out,src,verified):
    a=read(use(verified,'verified.json'))
    assert a['panel']==src and a['n']==288 and a['mode']=='full' and a['scope']=='continuation'
    tasks=[add_turn(x) for x in rows(use(src,'tasks.jsonl'))]
    assert all(len(x['trailer'])==len(tasks[0]['trailer']) for x in tasks)
    meta=dict(read(use(src,'info.json')),scope='review',origin=src,paired=verified,plan=sha(ROOT/'二次核查约定.md'))
    lines(out/'tasks.jsonl',tasks)
    lines(out/'samples.jsonl',rows(use(src,'samples.jsonl')))
    write(out/'info.json',meta)
    print(meta,len(tasks),len(tasks[0]['trailer']))
