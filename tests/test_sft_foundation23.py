import unittest
import tempfile
from unittest.mock import patch,MagicMock
import json
from pathlib import Path
from scripts.experiments.sft_foundation23.deploy import classify,complete,serve,verify_release
from scripts.experiments.sft_foundation23.model_io import validate_base
from scripts.experiments.sft_foundation23.arithmetic import screen,compute
from scripts.experiments.sft_foundation23.common import oracle


class TestReply(unittest.TestCase):
    def test_closed_study_never_calls_a_grader(self):
        from scripts.experiments.sft_foundation23 import grade
        with tempfile.TemporaryDirectory() as root, patch.object(grade,"LEDGER",Path(root)):
            service=MagicMock()
            (Path(root)/"final_group.json").write_text("{}",encoding="utf8")
            for tag in ("mix01","v4cycle02e4"):
                with self.assertRaisesRegex(RuntimeError,"closed"):
                    grade.main(Path(root),[tag],executor=service)
            service.assert_not_called()

    def test_fourth_budget_counts_all_attempts(self):
        from scripts.experiments.sft_foundation23.grade_fourth import scope, TAG
        directory=MagicMock()
        other=[f"old_{i}.00" for i in range(676)]
        other += [f"mix01_{i}.00" for i in range(140)]
        other += [f"mix01_{i}.01" for i in range(24)]+[f"old_{i}.01" for i in range(11)]
        fourth=[f"{TAG}_{i}.00" for i in range(140)]
        retries=[f"{TAG}_{i}.01" for i in range(10)]
        def check(names):
            directory.glob.return_value=[Path(n+".claim") for n in names]
            return scope(directory)
        self.assertEqual(check(other),(851,0))
        self.assertEqual(check(other+fourth+retries[:9]),(1000,9))
        with self.assertRaises(AssertionError):
            check(other+fourth+retries)
        with self.assertRaises(AssertionError):
            check(other+fourth[:-1]+retries)
        with self.assertRaises(AssertionError):
            check(other+["mix01_25.01"])

    def test_no_implicit_retry_or_redirect(self):
        from scripts.experiments.sft_foundation23.grade_fourth import ReadyGateway, httpx
        conn=MagicMock()
        conn.getresponse.return_value.status=200
        conn.getresponse.return_value.getheaders.return_value=[('content-type','application/json')]
        conn.getresponse.return_value.read.return_value=b'{"test":1}'
        data={"messages":[{"role":"user","content":"local test"}],"max_tokens":2500,"temperature":0}
        with patch("scripts.experiments.sft_foundation23.grade_fourth.HTTPSConnection",return_value=conn):
            transport=ReadyGateway()
            conn.connect.assert_called_once()
            with httpx.Client(transport=transport,trust_env=False,follow_redirects=False) as client:
                url='https://myai.bupt.edu.cn/llm-gw/v1/chat/completions'
                answer=client.post(url,json=data)
                self.assertEqual(answer.json(),{"test":1})
                self.assertEqual(json.loads(conn.request.call_args.kwargs['body']),data)
                with self.assertRaises(AssertionError):
                    client.post(url,json=data)
        conn.request.assert_called_once()
    def test_no_group_mean_when_incomplete(self):
        from scripts.experiments.sft_foundation23.analysis import summary,np
        marks=np.array([[1,2,3,4,3,2.5],[None]*6],dtype=float)
        out=summary(marks,[{"tokens":[1,151645],"content":"有内容"}]*2)
        self.assertEqual((out["n"],out["graded"],out["mean"]),(2,1,[None]*6))

    def test_literal_arithmetic_triage(self):
        v=screen("先看 3−3−3=0，再看 3÷3÷3=1。800×10+700×2=8600 元。0.2+0.1=0.3。")
        self.assertEqual([x["expected"] for x in v],["-3","1/3","9400","3/10"])
        self.assertEqual([x["match"] for x in v],[False,False,False,True])
        self.assertEqual(screen("x+2+3=7。12×3=36+0。"),[])
        self.assertEqual(compute("9-3*4+5"),2)
        self.assertEqual([x["match"] for x in screen("13÷5=2……3，7÷2=3余1，7÷2=2余3")],[True,True,False])
        with self.assertRaises(ValueError):
            compute("x+1")
    def test_cap(self):
        self.assertEqual(classify([45]*384,384),"length")
        for t in (151643,151645):
            self.assertEqual(classify([3]*383+[t],384),"eos")
            self.assertEqual(classify([3,t],384),"eos")
        for ids in ([],[1],[2]*385,[3,151645,3]):
            with self.assertRaises(ValueError):
                classify(ids,384)

    def test_retry(self):
        def answer(public,limit):
            return dict(limit=limit,ids=[1]*384+([2,151645] if limit>384 else []),
                        content="ok" if limit>384 else "partial",prompt_tokens=150)
        self.assertIsNone(complete(answer,[])["content"])
        x=complete(answer,[],True)
        self.assertEqual(x["content"],"ok")
        self.assertEqual([v["stop"] for v in x["attempts"]],["length","eos"])

    def test_replay_must_not_change_prefix(self):
        def changed(public,limit):
            return dict(limit=limit,ids=[limit]*limit,content="x",prompt_tokens=120)
        with self.assertRaises(ValueError):
            complete(changed,[],True)

    def test_empty_and_overflow(self):
        for n in (0,32768):
            def answer(public,limit):
                return dict(limit=limit,ids=[151645],content="",prompt_tokens=n)
            if n:
                with self.assertRaises(ValueError):
                    complete(answer,[])
            else:
                self.assertEqual(complete(answer,[])["status"],"empty")

    def test_reject_private(self):
        for k in ("teacher","reason","diagnosis","content","gold","strategy","messages"):
            with self.assertRaises(ValueError):
                serve(None,None,{"question_info":"X","history_info":[],k:"label"})

    def test_no_harness_or_base_substitution(self):
        with tempfile.TemporaryDirectory() as where:
            f=Path(where)
            (f/"checksums.json").write_text("{}",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                verify_release(f)
            with self.assertRaises(FileNotFoundError):
                validate_base(f)

    def test_second_truncation_is_not_complete(self):
        def answer(public,limit):
            return dict(limit=limit,ids=[1]*limit,content="middle",prompt_tokens=5)
        y=complete(answer,[],True)
        self.assertEqual(y["status"],"truncated")
        self.assertEqual(len(y["ids"]),768)
        self.assertIsNone(y["content"])
        self.assertEqual(y["unfinished"],"middle")

    def test_wrong_prompt_profile(self):
        class Stub:
            protocol="abc"
            def predict(self,row):
                return {}
        with self.assertRaisesRegex(ValueError,"Wrong public profile"):
            serve(Stub(),lambda x:x,{"question_info":"X","history_info":[]})

    def test_oracle_only_replaces_pair(self):
        x={"id":"a","prediction":"Conceptual Gap","public":[{"role":"system","content":"S"},
           {"role":"user","content":"题目\n学情记录\n{}\n预测诊断：Conceptual Gap\n教学策略：Conceptual Explanation\n请直接写教学反馈。"}]}
        z=oracle(x,{"diagnosis":"Procedural Error","strategy":"Stepwise Scaffolding","content":"do not expose","reason":"private"})
        self.assertEqual(x["prediction"],"Conceptual Gap")
        self.assertEqual(z["public"][0],x["public"][0])
        self.assertNotIn("private",str(z))
        self.assertNotIn("do not expose",str(z))
        self.assertEqual(z["public"][1]["content"],"题目\n学情记录\n{}\n预测诊断：Procedural Error\n教学策略：Stepwise Scaffolding\n请直接写教学反馈。")

if __name__=="__main__":
    unittest.main()
