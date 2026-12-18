from scripts.experiments.tutor_loop import task as t


def example(monkeypatch):
    monkeypatch.setattr(
        t,
        "bank",
        {
            k: {"stem": f"长{n}米，面积是多少？", "kc": [topic]}
            for n, (k, topic) in enumerate(
                [("1", "面积"), ("2", "面积"), ("3", "长度"), ("4", "面积")]
            )
        },
        raising=False,
    )
    return dict(
        uid="a", k="1", h=[["2", 1, 1000], ["3", 1, 2000], ["4", 0, 3000]], t=4000
    )


def test_change_without_position(monkeypatch):
    x = example(monkeypatch)
    assert [t.truth(v) for v in t.views([x])] == [{"2"}, set(), {"2"}, set()]
    assert t.truth(dict(x, h=[["1", 1, 1000]])) == set()


def test_prompt_boundary(monkeypatch):
    x = example(monkeypatch)
    assert t.public(x) == t.public(
        dict(
            x,
            uid="other",
            gold="wrong",
            answer="unseen",
            view="changed",
            private="hint",
            public="invalid",
        )
    )
    assert t.public(x) == t.teach(x, None)
    hint = t.teach(x, {"mode": "both", "lesson": "教师用"})
    assert "教师用" not in str(t.public(x)) and "教师用" in str(hint)
    assert "[3]" not in str(hint) and "[3]" in str(t.public(x))


def test_program_conflicts(monkeypatch):
    x = example(monkeypatch)
    assert t.key(x, "both") == ["2"]
    assert t.key(x, "ignore_topic") == ["2", "3"]
    assert t.key(x, "ignore_result") == ["2", "4"]


def test_opening_and_later_contradiction(monkeypatch):
    x, y, *_ = t.views([example(monkeypatch)])
    assert t.check(x, "你曾答对[2]。长和宽分别是多少？")["ok"]
    assert t.check(y, "从本题开始。长和宽分别是多少？")["ok"]
    assert t.check(x, "从本题开始。长和宽分别是多少？")["miss"]
    assert t.check(y, "从本题开始。你曾答对[2]，知道怎么求吗？")["false"]
    assert not t.check(x, "你曾答对[3]。先算长度吗？")["ok"]
    assert not t.check(y, "从本题开始。还记得上次怎么做吗？")["ok"]
    assert not t.check(y, "从本题开始。你知道答案是5吗？")["ok"]
    assert not t.check(y, "")["ok"]
