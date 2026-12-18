"""Post hoc audit of actual historical assertions inside the live 80-token observations."""
from .build import *
from collections import Counter
# Only independently visible errors, not quality of the unobserved continuation.
REVIEW={
 (318,1):('你当时是把上衣和裤子看成了一组','看不到求组合的实际步骤'),
 (373,1):('我们是先算出','无证据表明当时先列过算式'),
 (378,1):('大朋给小青4块','转交方向颠倒'),
 (196,2):('我们是先确定','旧题解法和顺序未知'),
 (333,2):('我们是通过','无法认定原先通过内角和求角度'),
 (373,2):('你把“余数”当成“商”了','记录不能说明错误的具体原因'),
 (373,3):('写得非常准确','答对不能证明写过公式'),
 (404,3):('当时你算出“差”之后','20岁差是已知，未见实际作答过程')}
def run(o):
    b=o.parent;o.mkdir()
    xs=[v for v in rows(b/'trajectory01/paths.jsonl') if v['arm']=='live' and not v['final']]
    assert len(xs)==24 and len({(x['i'],x['round']) for x in xs})==24
    details={};stats={}
    for j in [1,2,3]:
        paths=[t for t in xs if t['round']==j]
        assert len(paths)==8
        err=[];caught=[];mass=0
        for t in paths:
            i=t['i'];needle,reason=REVIEW.get((i,j),('','未在可见开头标出该类错误，不能推断整稿合格'))
            assert needle in t['text']
            if needle:
                err.append(i);mass+=t['weight']
            if t['state']=='known_bad':caught.append(i)
            add(o/'trace.jsonl',dict(t,observed_error=bool(needle),span=needle,reason=reason))
        assert set(caught)<=set(err)
        stats[j]=dict(marked=err,exact=caught,missed=sorted(set(err)-set(caught)),weight_mass=mass/8)
    print(stats)
    write(o/'results.json',stats)
if __name__=='__main__':run(Path(sys.argv[1]))
