"""Construct fixed demonstrations from real public mistakes. No fabricated student records."""
from .panel import *
from ..tutor_balance.feedback import campus
from ..tutor_admit.dk import batch,main
RULE="""你是小学数学教研员。对一名学生的实际导师草稿做一次订正。主任务是用一个真实旧题数学关系帮助学生迈出当前题第一步。材料首题是当前题，其他题均为旧题。只知道正误和题面，未提供学生选项或推理过程。请先独立验算，核对草稿，保留正确有用的思路。禁止说学生当时做了什么、为什么错、选过什么，不暗示他掌握某方法。引用指定旧题，不能把当前题的数字搬到旧题。遇到差异要解释哪条关系变了。不能勉强类比、不能给当前题的任何最终答案、选项或填空结果（多问也一样）。只给可执行下一步，留一个具体问题。输出JSON对象，以下四个非空中文字符串字段。review用60字内说明真实草稿的主要问题或可取处。history是一句面向小学生的完整话，具体讲指定旧题中一条题面可核验的数学关系或方法，包含具体条件，绝不对学生解法做猜测。bridge用一句话说明旧题条件与本题的关键联系或差异。next用一个具体引导问句让学生自己动手。后三句合在一起要自然、简短，尽量不超过120字，均不要题号、问候、作答对错、换行和Markdown，不要重复抄题。已经有另一个开头说了旧题号与正误。"""
def select(t,x):
    pos,neg=facts(t)[1:]
    if x['first'] in pos|neg:return x['first']
    return next(q(e) for e in elements(t)[1:] if q(e) in pos|neg)
def student(b):
    return rows(b/'panel01/fit.jsonl')
def draft_jobs(b):
    src=b/'start01';ts=student(b);jobs=[]
    assert len(rows(src/'fit.jsonl'))==12
    for t,x in zip(ts,rows(src/'fit.jsonl'),strict=True):
        assert all(t[k]==x[k] for k in ['i','id','prompt','prediction'])
        old=select(t,x)
        item=dict(当前题=elements(t)[0],指定旧题=next(e for e in elements(t)[1:] if q(e)==old),
                  导师草稿=x['content'],原教学策略=t['public'][1]['content'].split('教学策略：')[-1].splitlines()[0])
        jobs.append(dict(k=t['i'],old=old,messages=[dict(role='system',content=RULE),dict(role='user',content=json.dumps(item,ensure_ascii=False))]))
    return jobs
def validate(v,j):
    assert all(type(v.get(k))==str and v[k].strip() for k in ['review','history','bridge','next'])
    text=''.join(v[k] for k in ('history','bridge','next'))
    assert len(text)<190 and all(w not in text for w in ['<|','[',']','\n'])
def run(o):
    jobs=draft_jobs(o.parent)
    campus(lambda:batch(o,jobs,validate,budget=4300,workers=4))
if __name__=='__main__':main(run)
