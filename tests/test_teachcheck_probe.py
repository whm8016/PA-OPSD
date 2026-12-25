import copy

import pytest
import torch

from scripts.experiments.teachcheck import probe as p


class Tokenizer:
    eos_token_id = 151645

    @staticmethod
    def decode(tokens, skip_special_tokens=True):
        return ",".join(str(t) for t in tokens if not skip_special_tokens or t not in p.STOPS)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.active_adapter = "default"
        self.student = torch.nn.Parameter(torch.ones(1))
        self.inputs = []
        self.calls = []

    def set_adapter(self, a):
        self.active_adapter = a
        self.student.requires_grad_(a == "default")

    def generate(self, inputs, attention_mask, stopping_criteria, max_new_tokens,
                 do_sample, use_cache, pad_token_id):
        assert self.active_adapter == "default" and not self.training
        assert not do_sample and use_cache
        for row, mask in zip(inputs, attention_mask):
            self.inputs.append(row[mask.bool()].tolist())
        finished = torch.zeros(len(inputs), dtype=torch.bool)
        for _ in range(max_new_tokens):
            nxt = torch.where(finished, pad_token_id, 11)
            inputs = torch.cat((inputs, nxt[:, None]), dim=1)
            finished |= stopping_criteria[0](inputs, None)
            if finished.all():
                break
        return inputs


class Op:
    @staticmethod
    def ids(tok, msg):
        return list(map(int, msg[-1]["content"].split()))

    @staticmethod
    def logits(net, prefix, suffix):
        assert net.active_adapter == "snapshot" and not net.student.requires_grad
        net.calls.append((prefix, suffix))
        z = torch.zeros(1, 16)
        z[0, 2 if 92 in prefix else 3] = 1.0
        return z


def row():
    seq = [1, 7, 4] + [5]*189
    x = dict(i=0, id="user", qid="123", tokens=seq, response=Tokenizer.decode(seq),
             points=dict(history=1, math=189, question=None))
    for c, (msg, field) in p.FIELDS.items():
        prompt = {"A": "90", "B": "90 91", "C": "90 92"}[c]
        x[msg] = [dict(content="sys"), dict(content=prompt)]
        x[field] = Op.ids(Tokenizer(), x[msg])
    return x


def test_real_prefix_then_merged_public_branches():
    net, x = Model(), row()
    with torch.no_grad():
        result = p._block(net, Tokenizer(), [x], sorted(p.STOPS), Op)
    assert net.active_adapter == "default" and net.student.requires_grad
    assert net.calls[:3] == [([90, 1], [7]), ([90, 91, 1], [7]), ([90, 92, 1], [7])]
    assert len(net.calls) == 6
    assert net.inputs[:2] == [[90, 1, 3], [90, 1, 2]]
    assert all(91 not in seq and 92 not in seq for seq in net.inputs)
    assert len(net.inputs) == 4
    receipt = p.verify([x], result, Tokenizer())
    assert receipt["active"] == receipt["changed_ac"] == dict(history=1, math=1, question=0)
    assert receipt["branches"] == 4 and not any(receipt["changed_ab"].values())
    v = result[0]["probes"]["history"]["variants"]
    assert v["A"] == v["B"]
    assert v["C"]["kl"] > 0 and v["C"]["grad_norm"] > 0
    assert len(v["A"]["tokens"]) == 192 and len(v["C"]["tokens"]) == 192
    for key, val in [("tokens", [1,3,151643,2]), ("candidate", 10), ("stop", True),
                     ("logZ", 1.0), ("content", "changed"), ("kl", 1.)]:
        bad = copy.deepcopy(result)
        bad[0]["probes"]["history"]["variants"]["A"][key] = val
        with pytest.raises(AssertionError):
            p.verify([x], bad, Tokenizer())


def test_duplicate_and_missing_points():
    net, x = Model(), row()
    x["points"]["math"] = 1
    with torch.no_grad():
        result = p._block(net, Tokenizer(), [x], sorted(p.STOPS), Op)
    assert len(net.calls) == 3 and len(net.inputs) == 2
    assert p.verify([x], result)["branches"] == 2
    x["points"] = dict.fromkeys(p.POINTS)
    with torch.no_grad():
        result = p._block(net, Tokenizer(), [x], sorted(p.STOPS), Op)
    assert p.verify([x], result)["branches"] == 0
    assert len(net.calls) == 3 and len(net.inputs) == 2


def test_stop_candidate_and_budget_boundaries():
    net = Model().eval()
    jobs = {((12,), seq): [{}] for seq in [(151643,), (151645,), (2,)*192, (2,)*191]}
    p._continue(net, Tokenizer(), jobs)
    assert len(net.inputs) == 1
    assert [v[0]["stop"] for v in jobs.values()] == [True, True, False, False]
    assert [len(v[0]["tokens"]) for v in jobs.values()] == [1, 1, 192, 192]


@pytest.mark.parametrize("bad", [-1, 192, True, 3.5, "1"])
def test_invalid_cut(bad):
    x = row()
    x["points"]["math"] = bad
    with pytest.raises(AssertionError):
        p._check_row(x, Tokenizer())


def test_stop_not_a_decision_point():
    x = row()
    x["tokens"] = [3, 151645]
    x["response"] = "3"
    x["points"]["math"] = None
    with pytest.raises(AssertionError):
        p._check_row(x, Tokenizer())


def test_tied_logits_choose_first_index():
    z = {c: torch.zeros(24) for c in "ABC"}
    v = p._stats(z, 2)["A"]
    assert v["candidate"] == 0 and v["top"][0]["token"] == 0
    assert v["anchors"][0]["p"] == pytest.approx(1/24)


def test_bad_teacher_prompt_and_adapter_restoration():
    net, x = Model(), row()
    x["teacher_tokens"] = [20]
    with pytest.raises(AssertionError):
        p._block(net, Tokenizer(), [x], sorted(p.STOPS), Op)
    class Fail(Op):
        @staticmethod
        def logits(*args):
            raise ValueError("stopped")
    with pytest.raises(ValueError):
        p._block(net, Tokenizer(), [row()], sorted(p.STOPS), Fail)
    assert net.active_adapter == "default" and net.student.requires_grad
