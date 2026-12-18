import numpy as np
from scripts.experiments.tutor_peer.policy import fit, find, choice, split, objective
from scripts.experiments.tutor_peer.placebo import slope, permuted
from scripts.experiments.tutor_peer.diagnose import pair


def test_quadratic_threshold():
    assert slope([-1.999]) > 0 and slope([-2.001]) < 0
    assert abs(slope([-2])) < 1e-8
    assert slope([0.2, -0.2]) > 0


def test_no_private_readout():
    r = {"base": np.array([0.2, 0.4]), "X": np.eye(2)}
    assert choice(r, np.zeros(2)) == 1
    assert choice(dict(r, own=np.array([1.0, 0.0]), peer=None), np.zeros(2)) == 1
    assert permuted([r], "preference", 42)[0] is r


def test_fit_sign_and_grad():
    data = [dict(X=np.eye(2), base=np.array([0.2, 0.4]))]
    w, v = fit(data, [dict(i=0, winner=0, loser=1)])
    assert v["grad"] < 1e-5 and w[0] > 0 > w[1]
    assert choice(data[0], w) == 0
    assert objective(w, np.array([[1, -1]]), np.array([-0.2]))[0] < v["loss0"]


def test_disagreement_rejected():
    r = dict(
        q="1",
        peers=[1],
        own=np.array([0.1, 0.3]),
        peer=np.array([0.3, 0.1]),
        X=np.eye(2),
        base=np.array([0.5, 0.2]),
    )
    assert not find([r], None, [0], np.zeros(2), "live", 1)
    assert len(find([r], None, [0], np.zeros(2), "own", 1)) == 1
    r["peer"] = np.array([0.2, 0.5])
    assert find([r], None, [0], np.zeros(2), "live", 1)[0]["winner"] == 1


def test_question_groups():
    data = [
        dict(
            q=str(k // 3),
            peers=[k // 3 * 3 + j for j in range(3) if k // 3 * 3 + j != k],
        )
        for k in range(420)
    ]
    parts = split(data, 1216)
    assert len(parts) == 6 and len({data[i]["q"] for g in parts for i in g}) == 140


def test_common_missing_score():
    rows = [dict(q="t", scores=[None, [3] * 6])]
    a, b = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    assert pair(rows, a, a, [0])["bounds"] == [0.0, 0.0]
    assert pair(rows, a, b, [0])["bounds"] == [-2.0, 2.0]
    assert pair(rows, (a + b) / 2, b, [0])["bounds"] == [-1.0, 1.0]
