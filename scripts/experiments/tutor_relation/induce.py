"""Focus on the failure identified in audit01, with literal historical evidence."""
from .source import *
def induce(o):
    cases=json.loads(rows(o.parent/'derive01/jobs.jsonl')[0]['messages'][1]['content'])
    assert [t['i'] for t in cases]==[t['i'] for t in sources()]
    for t in cases[:2]:
        t['successful_segment']=quotes[t['i']]
        assert t['successful_segment'] in t['drafts'][0]
    prompt="""从这六位学生的7B导师真实草稿归纳一条跨数学主题可用的教学经验。每人context第一题为当前，后面为过去，只记录答题正误。前两人的successful_segment由研究者标明。两份都成功的局部也可以学习。请找出如何用一条具体可核实的旧题关系给学生提示而不误导眼前这题，特别看两题条件不同的失败。只总结可执行的教学动作，不能概括为某种题型的解法，不能给固定话术。仅返回JSON，positive为从前两位成功片段中选取的一处6至18字连续原文，negative为从六位任一草稿中逐字复制的一处6至18字的误导短语，failure_id为对应整数i。when、action、avoid为给备课导师的简短指令，分别写启用条件、教学动作、禁用条件或替代动作，三项共不超过160字，不能出现具体人名、数字或题号。"""
    jobs=[dict(k=1,messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(cases,ensure_ascii=False))])]
    def validate(v,_):
        assert 0<sum(len(v[k]) for k in ['when','action','avoid'])<=160
        assert all(type(v[k])==str and v[k] for k in ['when','action','avoid'])
        assert len(v['positive'])>=6 and any(v['positive'] in x for x in quotes.values())
        assert len(v['negative'])>=6 and any(v['negative'] in x for t in cases if t['i']==v['failure_id'] for x in t['drafts'])
    campus(lambda:batch(o,jobs,validate,budget=5200,workers=1))
if __name__=='__main__':main(induce)
