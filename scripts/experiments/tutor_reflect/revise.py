from .induce import *
def next_jobs():
    z=jobs()
    z[0]['messages'][0]['content']+="""
关键证据边界：被修正的对象是导师草稿，绝非学生思路。学生只留下题目和正误，绝不能说学生用了什么方法、犯过什么具体错误、掌握什么概念。可编辑的只有导师对题面事实或数量关系的陈述和本题教学动作。请分别给出题面核对、当前题计算检查、只保留有依据部分的流程。positive 和 negative 必须是一对可直接朗读的好、坏导师发言，例中用占位符，举例不得使用阿拉伯数字。禁用条件必须明确禁止推测作答过程。evidence 必须包含四个学生各自的一处原稿依据。"""
    return z
def verify(v,j):
    check(v,j)
    assert {x['i'] for x in v['evidence']}=={60,135,288,386}
def run(o):
    assert (o.parent/'退回.md').exists()
    batch(o,next_jobs(),verify,budget=4500,workers=1)
if __name__=='__main__':main(run)
