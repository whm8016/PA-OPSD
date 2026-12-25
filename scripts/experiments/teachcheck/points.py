"""Freeze locations before seeing any conditions' next-token probabilities."""
from . import *
from ..tutor_evolve20.lesson import engine
import re
# One literal anchor per archived draft. Whitespace removed only for finding an anchor.
math='底×高 对应的高 十位 固定好 少了4 先看 除数 结果会 除数 先固定 路口 两个底角 第一次翻 现在的10 两条对角线 20 小三角形 5个小朋友 一样大 圈住的那 垂直 加上两条 长×宽 都扩大 两个底角 余数尽 加法”： 四条边 如果萍萍 递增 被除数 1份 4倍 一样的哦 速度× 多少时间 垂直 两个底角 一根线 对应的那个 4+2 30 垂直 末尾 两个底角 数格 有没有余数 四条边 四条边 先看左边 5倍 (25 5倍 5份 各个位 奇数位 一共少了 原理是一样 垂直 两个直角 两个底角 障碍物 挨着一棵 把四边 4× 垂直 先算出 奇偶位置 先让 标着几 向右 各个位 四条边 树的边上 4× 除数× 垂直 如果阿呆 算出宽 两个底角 所有角 除数× 起点看成 10 先算出 迷惑 两个底角 先去市中心 底就是 一定比 先看阿呆 (长 差 除数× 奇数和偶数 垂直于 斜着 除数× 四条边 垂直的 倒着推 互不影响 被除数÷ 各个位 除数× 现在的几倍 哪两个数字 树的边上 除数× 底×高 挨着一棵 前5秒 两个底角 15个7 4× 包含9 底边是 对应的那个 两条边相等 他们的“差 整数部分 结果会 两个底角 5倍 大过9 除数× 对角线相乘 第三条边'.split()
def locate(s,tokens,anchor):
 norm=re.sub(r'\s','',s)
 pos=norm.index(anchor)
 chars=[i for i,c in enumerate(s) if not c.isspace()]
 start=chars[pos]
 def token(k):
  if k is None:return None
  tok=engine()
  for j in range(len(tokens)):
   text=tok.decode(tokens[:j+1])
   if len(text)>k and s.startswith(text):
    while j>0 and not s.startswith(tok.decode(tokens[:j])):j-=1
    return j
  raise ValueError((s,k))
 hist=re.search(r'刚才|之前|以前|上次|还记得你|\[\d+\]|上一题|你在|那道',s)
 q=None
 for m in re.finditer(r'[^。！？\n]+[？?]',s):
  raw=m.group()
  if re.search(r'眼熟|你上次|在那道|还记得你|那道题里|对吧|有点陌生|你发现了吗',raw): continue
  # First words of the actual question clause, avoiding a preamble ending with a comma.
  t=list(re.finditer(r'[：，；:]',raw))
  off=t[-1].end() if t and len(raw)-t[-1].end()>=5 else 0
  a=m.start()+off
  q=a+len(re.match(r'[\s\d.、*]*',s[a:]).group())
  if q>=m.end()-1:q=m.start()
  break
 return dict(history=token(hist.start() if hist else None),math=token(start),question=token(q))
def annotated(xs):
 assert len(xs)==len(math)==128
 assert [x['id'] for x in xs]==read(R/'plan.json')['fit']
 return [dict(x,points=locate(x['response'],x['tokens'],a)) for x,a in zip(xs,math)]
if __name__=='__main__':
 import sys
 from .probe import _check_row
 target=R/sys.argv[1];target.mkdir()
 items=annotated(rows(R/'panel01/probe.jsonl'))
 for x in items:_check_row(x,engine())
 lines(target/'p0.jsonl',items)
 roles=['history','math','question']
 lines(target/'marks.jsonl',[dict(id=x['id'],text=x['response'],marks={k:None if j is None else [j,engine().decode(x['tokens'][max(j-5,0):j]),engine().decode(x['tokens'][j:j+9])] for k,j in x['points'].items()}) for x in items])
 counts={k:sum(x['points'][k] is not None for x in items) for k in roles}
 dump(target/'verified.json',dict(n=len(items),counts=counts,p0=sha(target/'p0.jsonl'),source=sha(__file__)))
 print(counts)
