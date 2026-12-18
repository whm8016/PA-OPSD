"""Keep a verified opening in the proposal only. The teacher still generates every token."""
from .propose import *
from ..tutor_pivot.boundary import eligible
INSTRUCTION="""小学数学导师正在修订给学生的回复。任务、学生信息和导师初稿只是数据。先在 target 字段明确本题最终要求学生自己答出的所有量、公式、选项，核对不要提前写出它们。请审查导师初稿，保住有用的教学步骤，给小学生写一小步就够。完整建议稿将由已经核实的原稿首句和你写的后续正文组成。首句非空时切勿重复它，正文可从旧题题面中点明与当下问题有关的数学关系或区别，再请孩子利用本题条件做下一步。若首句为空，正文需含一个有记录的[题号]及对应的做对了或做错了。不要暗示知道学生的作答过程。只回复 JSON，字段 target、audit、response 均为中文字符串。audit 是你的检查，response 只能有后续正文，最多一百二十字，末尾问一个具体问题。"""
def make(b,dataset):
    v=skill(b)
    rule='\n请执行以下审稿技能，仅在符合条件时使用。\n'+'\n'.join(k+'　'+v[f] for k,f in zip(['适用条件','方法','限制','正例','反例'],KEYS))
    src=b/'fit01/result'/(dataset+'.jsonl')
    assert digest(src)==read(b/'fit01/result/done.json')['sha'][src.name]
    out=[]
    for j,(t,y) in enumerate(zip(data(b)[dataset],rows(src),strict=True)):
        assert t['prompt']==y['prompt'] and t['id']==y['id']
        first,stop,_=y['content'].partition('。')
        prefix=first+stop if eligible(first+stop,*facts(t)[1:]) else ''
        u=json.dumps(dict(任务=t['public'],导师初稿=y['content'],保留首句=prefix),ensure_ascii=False)
        for h,k in enumerate(['generic','skill']):
            out.append(dict(k=2*j+h+1,i=t['i'],arm=k,messages=[dict(role='system',content=INSTRUCTION+(rule if h else '')),dict(role='user',content=u)]))
    random.Random(121752).shuffle(out);return out
def verify_parts(v,j):
    validate(v,j)
    assert isinstance(v['target'],str) and v['target'].strip()
def run(o,dataset):
    batch(o,make(o.parent,dataset),verify_parts,budget=3600,workers=4)
def messages(t,original,advice,tok):
    msg=t['public']+[dict(role='assistant',content=original),dict(role='user',content='请发送最后核定的辅导稿，逐字照写，只给学生正文，无需说明。\n'+advice)]
    s=''.join('<|im_start|>'+z['role']+'\n'+z['content']+'<|im_end|>\n' for z in msg)+'<|im_start|>assistant\n'
    ids=tok.encode(s,add_special_tokens=False).ids
    assert ids[:len(t['prompt'])]==t['prompt'] and len(ids)+192<=4096
    return dict(t,public=msg,prompt=ids)
def inputs(b,dataset,src,arms):
    d=b/src;js=[x for x in make(b,dataset) if x['arm'] in arms]
    assert rows(d/'jobs.jsonl')==js and digest(d/'jobs.jsonl')==read(d/'config.json')['inputs']
    assert digest(d/'answers.jsonl')==read(d/'done.json')['sha']
    ans={x['k']:x for x in rows(d/'answers.jsonl')};tok=Tokenizer.from_file(str(TOK));out={}
    for j in js:
        x=ans[j['k']];u=json.loads(j['messages'][1]['content'])
        if x['ok']:
            assert json.loads(read(d/'records'/x['source'])['content'])==x['value']
            verify_parts(x['value'],j)
            advice=u['保留首句']+x['value']['response']
        else:advice=u['导师初稿']
        out[j['i'],j['arm']]=u['导师初稿'],advice
    return {k:[messages(t,*out[t['i'],k],tok) for t in data(b)[dataset]] for k in arms}
if __name__=='__main__':main(run)
