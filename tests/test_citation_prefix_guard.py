import pytest
import torch

from scripts.experiments.study_cards.citation_prefix.run import protected_choices
from scripts.experiments.study_cards.citation_prefix.branch import locate, digits, backward
from scripts.experiments.study_cards.bridge_opd import loss_fn


@pytest.mark.parametrize("good,earlier,wrong", [
    ("568", "2063", "209"), ("2423", "1101", "1337"), ("1101", "378", "369"),
    ("243", "2414", "2412")
])
def test_excluded_success_does_not_receive_negative_supervision(good, earlier, wrong):
    table = digits(lambda x: [ord(x)])
    shared = ""
    for x, y in zip(good, wrong):
        if x != y:
            break
        shared += x
    seq = list(map(ord, "你在[" + shared + "?"))
    opts = {good: 1, wrong: 0}
    decode = lambda t: "".join(map(chr, t))
    old = locate(seq, decode, table, opts)
    assert table[earlier[len(shared)]] in old["neg"]
    new = protected_choices(opts, [good, earlier])
    assert locate(seq, decode, table, new) is None
    assert protected_choices(opts, [good]) == opts
    assert opts == {good: 1, wrong: 0}


def test_conflicting_labels_fail_closed():
    with pytest.raises(ValueError):
        protected_choices({"12": 1, "13": 0}, ["12","13"])


@pytest.mark.parametrize("arm",["teacher","evidence"])
def test_fallback_gradient_equals_unmodified_online_kl(arm):
    x = torch.randn(9,17,requires_grad=True)
    t = torch.randn_like(x)
    baseline = torch.autograd.grad(0.5*loss_fn(x,t,"forward")/4,x)[0]
    opts = protected_choices({"568":1,"209":0},["568","2063"])
    assert opts == {}
    d = locate([0,1],lambda _: "你在[", {},opts)
    _, record = backward(x,t,loss_fn(x,t,"forward"),d,arm,4)
    assert record is None and torch.equal(x.grad,baseline)
