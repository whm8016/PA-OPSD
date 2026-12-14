import ast
import unittest
from pathlib import Path
import re
import torch
from torch.nn import functional as F
from types import SimpleNamespace

src=Path(__file__).resolve().parents[1]/'scripts/experiments/study_cards/relation_opd.py'
scope=dict(torch=torch,F=F,re=re)
for node in ast.parse(src.read_text(encoding='utf8')).body:
    if isinstance(node,ast.FunctionDef) and node.name in ('transition','msg'):
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),scope)
transition=scope['transition'];msg=scope['msg']

class TestContrast(unittest.TestCase):
    def test_public(self):
        r=dict(c='题1\n知识点: 测量',h='question_951-image_0\n知识点: 测量',y=1)
        self.assertEqual(msg(r),msg(dict(r,y=0)))
        self.assertNotEqual(msg(r,True),msg(dict(r,y=0),True))
        self.assertNotIn('951',str(msg(r)))
        self.assertNotIn('测量',str(msg(r,hide=True)))

    def test_transition(self):
        s=torch.tensor([[1.,0.],[2.,4.],[3.,5.],[8.,0.]],requires_grad=True,dtype=torch.float64)
        t=torch.tensor([[.8,.2],[.1,.9],[.6,.4],[.4,.6]],dtype=s.dtype)
        mask=torch.tensor([1.,0.])
        loss=transition(s,t,mask)
        ratio=(t[0]/t[1]).sqrt()
        p=ratio/ratio.sum()
        d=(s[0]-s[1])/2
        expected=(p*(p.log()-d.log_softmax(-1))).sum()
        torch.testing.assert_close(loss,expected)
        loss.backward()
        torch.testing.assert_close(s.grad[0],(d.softmax(-1)-p)/2)
        torch.testing.assert_close(s.grad[0],-s.grad[1])
        self.assertEqual(s.grad[2:].abs().sum().item(),0.)
        self.assertEqual(transition(s,t,0*mask).item(),0.)
        torch.testing.assert_close(transition(s+torch.tensor([3.,-2.]),t,mask),loss)
        j=[1,0,3,2]
        torch.testing.assert_close(transition(s[j],t[j],mask),loss)
