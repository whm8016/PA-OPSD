import torch
import pytest

from scripts.experiments.math_tutor_opd.step_token_opd import FrozenTeacher, messages, offsets, sparse_kl


def test_sparse_kl_matches_exact_partition_and_gradient():
    x=torch.tensor([1.0,0.2,-1.0,0.8],requires_grad=True)
    y=torch.tensor([0.4,0.15,0.1,0.35])
    actual=sparse_kl(x,[0,3],y[[0,3]].log().tolist())
    p=x.softmax(0)
    pp=torch.stack([p[0],p[3],p[1]+p[2]])
    qq=torch.tensor([0.4,0.35,0.25])
    expected=(qq*(qq.log()-pp.log())).sum()
    assert torch.allclose(actual,expected,atol=1e-6)
    assert torch.allclose(torch.autograd.grad(actual,x,retain_graph=True)[0],torch.autograd.grad(expected,x)[0],atol=1e-6)


def test_eos_and_teacher_privilege_boundary():
    assert offsets([12,15,0,8,9,7],0)==[0,2]
    assert offsets([0],0)==[0]
    assert "SECRET" not in str(messages("student work"))
    assert "SECRET" in str(messages("student work","SECRET"))


def test_unshared_control_cannot_enter_rollout_and_its_mass_stays_in_tail():
    teacher = FrozenTeacher("http://127.0.0.1:1", {5}, 151645)
    with pytest.raises(ValueError, match="unmapped"):
        teacher.target([4, 3], [128247])
    probs = [{"id": i, "logprob": p} for i, p in [(5, -2.), (128247, -3.), (151645, -4.)]]
    teacher.post = lambda path, data: {"truncated": False, "tokens_evaluated": len(data["prompt"]),
                                       "completion_probabilities": [{"top_logprobs": probs}]}
    assert teacher.target([4, 3], [5]) == ([5, 151645], [-2., -4.])
