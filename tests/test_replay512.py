import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from scripts.experiments.study_cards.content_compare import generate
from scripts.experiments.replay512 import BATCH
from scripts.experiments.replay512.stage import validate


class Model:
    generation_config = SimpleNamespace(eos_token_id=[151643, 151645])

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, inputs, **kwargs):
        self.settings = kwargs
        n = kwargs["max_new_tokens"]
        y = torch.full((len(inputs), n), 42)
        y[0, -1] = 151645
        y[1, 1] = 151643
        return torch.cat([inputs, y], dim=1)


class TestReplay(unittest.TestCase):
    def test_caps_and_eos(self):
        model = Model()
        tok = SimpleNamespace(eos_token_id=151645)
        for limit in (192, 512):
            kw = {} if limit == 512 else {"max_new_tokens": limit}
            a, b, c = generate(model, [[1, 2], [1], [2]], tok, **kw)
            self.assertEqual(model.settings["max_new_tokens"], limit)
            self.assertFalse(model.settings["do_sample"])
            self.assertEqual(
                model.settings["attention_mask"].tolist(), [[1, 1], [0, 1], [0, 1]]
            )
            self.assertEqual(
                (len(a), a[-1], b, len(c), c[-1]),
                (limit, 151645, [42, 151643], limit, 42),
            )
        for limit in (None, 0, True, 32768):
            with self.assertRaises(ValueError):
                generate(model, [[1]], tok, max_new_tokens=limit)

    def test_alignment(self):
        self.assertEqual(BATCH, dict(M1=4, M2=4, M2u=4, demo=12, ce=12))
        xs = [
            dict(id=i, prompt=[1], prediction="x", tokens=[42] * 192, content="a")
            for i in range(140)
        ]
        ys = [
            dict(x, finish="eos", tokens=x["tokens"] + [151643], content="ab")
            for x in xs
        ]
        self.assertEqual(validate("M2", xs, ys), [])
        ys[0]["tokens"][1] = 8
        self.assertEqual(validate("M2", xs, ys), [1])
        ys[0]["prompt"] = [3]
        with self.assertRaises(AssertionError):
            validate("M2", xs, ys)

    def test_no_calls_over_cap(self):
        import tempfile
        from pathlib import Path
        from scripts.experiments.replay512 import score

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(score, "D", Path(tmp)),
            patch.object(score, "execute") as execute,
            patch.object(score, "count", return_value=1500),
            patch.object(score, "service") as service,
        ):
            score.invoke_ic(Path(tmp), [{"uid": "test"}], 1, 20)
            service.assert_not_called()
            with self.assertRaises(RuntimeError):
                score.grade("M1", {"official": [{}]})
            execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
